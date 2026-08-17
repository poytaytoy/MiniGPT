// build.rs
 use cmake;

fn main() {    
    println!("cargo:rerun-if-changed=cuda_api/CMakeLists.txt");
    println!("cargo:rerun-if-changed=cuda_api/src/");
    println!("cargo:rerun-if-changed=cuda_api/include/");

    let dst = cmake::build("cuda_api"); 
    
    println!("cargo:rustc-link-search=native={}/lib", dst.display());
    println!("cargo:rustc-link-lib=static=cuda_api");
}
