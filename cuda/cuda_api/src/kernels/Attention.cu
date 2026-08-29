// #include "Tensor-op.cuh"
// #include "Tensor.cuh"
// #include <cstdint>
// #include <cuda_fp16.h>
// #include <cuda_tile.h>
// #include <random>

// /*
//     Implementation of the Flash Attention Fusion Kernel: https://arxiv.org/pdf/2205.14135
// */

// //! Holy fuck cuTiles is beyond garbage NEVER FUCKING USE IT;

// namespace{
//     namespace ct = cuda::tiles;
//     using namespace ct::literals;
//     using TensorDevice2D = Tensor::Tensor<half, Tensor::Device, 2>; 
//     using B_TensorDevice2D = Tensor::BorrowedTensor<half, Tensor::Device, 2>;
//     using M_TensorDevice2D = Tensor::MutableBorrowedTensor<half, Tensor::Device, 2>;
// }

// template<int tile_rows, typename Index>
// __tile__ ct::tile<float, ct::shape<tile_rows, tile_rows>> apply_causal_mask(
//     ct::tile<float, ct::shape<tile_rows, tile_rows>> scores,
//     Index query_tile_row,
//     Index key_tile_row,
//     uint32_t key_row_count
// ) {
//     using index_vector_t = ct::tile<uint32_t, ct::shape<tile_rows>>;

//     using score_tile_t = ct::tile<float, ct::shape<tile_rows, tile_rows>>;

//     auto offsets = ct::iota<index_vector_t>();

//     auto query_indices = ct::reshape(offsets, ct::shape<tile_rows, 1>{}) + query_tile_row * tile_rows;

//     auto key_indices = ct::reshape(offsets, ct::shape<1, tile_rows>{}) + key_tile_row * tile_rows;

//     auto valid = (key_indices <= query_indices) && (key_indices < key_row_count);

//     return ct::select(
//         valid,
//         scores,
//         ct::full<score_tile_t>(-INFINITY)
//     );
// }

// template <int tile_row, int tile_col>
// __tile__ ct::tile<float, ct::shape<tile_row, tile_col>> dropout(
//     ct::tile<float, ct::shape<tile_row, tile_col>> x,
//     float dropout_prob,
//     uint64_t seed, 
//     uint32_t row, 
//     uint32_t column,
//     uint32_t num_of_col_tiles 
// )
// {
//     uint32_t seed_lo = uint32_t(seed);
//     uint32_t seed_hi = uint32_t(seed >> 32);

//     using Tile = ct::tile<uint32_t, ct::shape<tile_row, tile_col>>; 

//     constexpr unsigned int M0 = 0xD2511F53u;
//     constexpr unsigned int M1 = 0xCD9E8D57u;
//     constexpr unsigned int W0 = 0x9E3779B9u;
//     constexpr unsigned int W1 = 0xBB67AE85u;

//     auto flat_idx = ct::iota<ct::tile<uint32_t, ct::shape<tile_row * tile_col>>>();
//     uint32_t tile_id = row * num_of_col_tiles + column;
//     uint32_t base = tile_id * (tile_row * tile_col);

//     auto c0 = ct::reshape<Tile>(flat_idx) + base;
//     auto c1 = ct::full<Tile>(0u);
//     auto c2 = ct::full<Tile>(0u);
//     auto c3 = ct::full<Tile>(0u);

//     unsigned int k0 = seed_lo;
//     unsigned int k1 = seed_hi;

//     for (int round = 0; round < 10; ++round) {
//         auto lo0 = c0 * M0;
//         auto lo1 = c2 * M1;

//         auto hi0 = ct::mulhi(c0, M0);
//         auto hi1 = ct::mulhi(c2, M1);

//         auto n0 = hi1 ^ c1 ^ k0;
//         auto n1 = lo1;
//         auto n2 = hi0 ^ c3 ^ k1;
//         auto n3 = lo0;

//         c0 = n0;
//         c1 = n1;
//         c2 = n2;
//         c3 = n3;

//         k0 += W0;
//         k1 += W1;
//     }


//     auto c0_float = ct::element_cast<float>(c0); 
//     c0_float *= (1.0f / 4294967296.0f);

//     return ct::select(
//         c0_float >= dropout_prob, 
//         x * (1.0f / (1.0f - dropout_prob)), 
//         ct::zeros<ct::tile<float, ct::shape<tile_row, tile_col>>>()
//     );
// }

// constexpr float dropout_prob = 0.0f;  

// template<int tile_rows, int tile_columns, bool casual, bool dropout>
// __tile_global__ void flash_attention(
//     B_TensorDevice2D Q,
//     B_TensorDevice2D K,
//     B_TensorDevice2D V, 
//     M_TensorDevice2D O,
//     uint64_t seed = 0u 
// ){
//     auto k = ct::assume_aligned<16>(K.data); 
//     auto q = ct::assume_aligned<16>(Q.data);
//     auto v = ct::assume_aligned<16>(V.data);
//     auto o = ct::assume_aligned<16>(O.mutable_data);

//     using tile_shape_t = ct::shape<tile_rows, tile_columns>;
//     using tile_shape_eq_t = ct::shape<tile_rows, tile_rows>; 
    
//     constexpr tile_shape_t tile_shape{};

//     auto kView = ct::partition_view{ct::tensor_span{k, ct::extents{K.dim[0], K.dim[1]}}, tile_shape};
//     auto qView = ct::partition_view{ct::tensor_span{q, ct::extents{Q.dim[0], Q.dim[1]}}, tile_shape};
//     auto vView = ct::partition_view{ct::tensor_span{v, ct::extents{V.dim[0], V.dim[1]}}, tile_shape};
//     auto oView = ct::partition_view{
//         ct::tensor_span{o, ct::extents{O.dim[0], O.dim[1]}},
//         tile_shape
//     };

//     auto ell = ct::zeros<ct::tile<float, ct::shape<tile_rows, 1>>>();
//     auto max = ct::full<ct::tile<float, ct::shape<tile_rows, 1>>>(-INFINITY);
//     const int tile_row_count = (K.dim[0] + tile_rows - 1) / tile_rows;
//     const int tile_column_count = (K.dim[1] + tile_columns - 1) / tile_columns;
//     const int output_tile_column_count = (V.dim[1] + tile_columns - 1) / tile_columns;

//     auto [query_tile_row, _y, _z] = ct::bid();

//     for (auto key_tile_row : ct::irange(0, tile_row_count)) {
//         auto s = ct::zeros<ct::tile<float, tile_shape_eq_t>>();

//         for (auto tile_column : ct::irange(0, tile_column_count)) {
//             s = ct::mma(
//                 qView.load_masked(query_tile_row, tile_column),
//                 ct::transpose(kView.load_masked(key_tile_row, tile_column)),
//                 s
//             );
//         }

//         s = s * (1.0f / sqrtf(static_cast<float>(Q.dim[1])));

//         if constexpr (casual){
//             s = apply_causal_mask(s, query_tile_row, key_tile_row, Q.dim[0]);
//         }

//         auto max_local = ct::reduce_max(s, 1_ic);

//         auto P = ct::exp(s - ct::broadcast(max_local, tile_shape_eq_t{}));
//         auto ell_local = ct::sum(P, 1_ic);
        
//         if constexpr(dropout){
//             P = dropout(P, dropout_prob, seed, query_tile_row, key_tile_row, tile_column_count);
//         }
//         auto P_half = ct::element_cast<half>(P);

//         auto max_new = ct::max(max, max_local);
//         auto previous_scale = ct::exp(max - max_new);
//         auto current_scale = ct::exp(max_local - max_new);
//         auto ell_new = previous_scale * ell + current_scale * ell_local;

//         for (auto output_tile_column : ct::irange(0, output_tile_column_count)) {
//             auto O_i = oView.load_masked(query_tile_row, output_tile_column);
//             auto weighted_O_i = (previous_scale * ell) * O_i;

//             auto pv = ct::zeros<ct::tile<float, tile_shape_t>>();
//             pv = ct::mma(
//                 P_half,
//                 vView.load_masked(key_tile_row, output_tile_column),
//                 pv
//             );

//             auto new_softmax_sum = weighted_O_i + current_scale * pv;
//             auto O_new = new_softmax_sum / ell_new;

//             oView.store_masked(
//                 ct::element_cast<half>(O_new),
//                 query_tile_row,
//                 output_tile_column
//             );
//         }

//         ell = ell_new;
//         max = max_new;
//     }
// }

// template<int tile_rows, int tile_columns, bool causual, bool dropout>
// Tensor::Tensor<half, Tensor::Device, 2> launch_flash_attention(
//     TensorDevice2D& X,
//     TensorDevice2D& Q,
//     TensorDevice2D& K, 
//     TensorDevice2D& V
// ){
//     TensorDevice2D Q_x = Tensor::mult(X, Q, false, false); 
//     TensorDevice2D K_x = Tensor::mult(X, K, false, false); 
//     TensorDevice2D V_x = Tensor::mult(X, V, false, false);
//     TensorDevice2D O = Tensor::Tensor<half, Tensor::Device, 2>::zeros(Q_x.dim); 

//     int kernels_needed = (Q_x.dim[0] + tile_rows - 1) / tile_rows;

//     uint64_t seed = 0; 

//     if constexpr (dropout){
//         std::random_device rd;
//         seed = (uint64_t(rd()) << 32) | uint64_t(rd());
//     }

//     flash_attention<tile_rows, tile_columns, causual, dropout><<<kernels_needed, 1>>>(Q_x, K_x, V_x, O, seed);
    
//     return O; 
// }

// //TODO make the SIMT version (future tho)