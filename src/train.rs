use std::borrow::Borrow;
use std::io::{BufRead, BufReader};
use std::sync::Arc;
use anyhow::Result;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Ordering;
use regex::Regex;
use std::fs::File;
use std::ops::Index;
use serde::Serialize;

#[derive(Debug, Clone, Eq, PartialEq, Hash)]
struct Splice {
    splice: Arc<Vec<u8>>
}

impl Splice {
    fn new(splice: &[u8]) -> Splice {
        Splice { splice: Arc::new(splice.to_vec()) }
    }


    fn as_slice(&self) -> &[u8] {
        self.splice.as_slice()
    }
}

// Needed for the Hashmap
impl Borrow<[u8]> for Splice {
    fn borrow(&self) -> &[u8] {
        self.splice.as_slice()
    }
}

#[cfg(test)]
mod test_splice {
    use super::*;

    #[test]
    fn test_splice_new() {
        let splice = Splice::new(&[1, 2, 3]);
        assert_eq!(splice.as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn test_splice_borrow() {
        let splice = Splice::new(&[1, 2, 3]);
        let borrowed: &[u8] = splice.borrow();
        assert_eq!(borrowed, &[1, 2, 3]);
    }
}

struct SpliceDatabase{
    splice_db: HashMap<Splice, Splice>
}

impl SpliceDatabase{
    fn new() -> SpliceDatabase {
        SpliceDatabase { splice_db: HashMap::new() }
    }

    // Returns the canonical Splice for these bytes, interning it if it hasn't been seen before
    fn insert(&mut self, splice: &[u8]) -> Splice {
        if let Some(existing) = self.splice_db.get(splice) {
            return existing.clone();
        }

        let splice_ref = Splice::new(splice);
        self.splice_db.insert(splice_ref.clone(), splice_ref.clone());
        splice_ref
    }

    fn get(&self, splice: &[u8]) -> Option<Splice>{
        self.splice_db.get(splice).cloned()
    }
}

#[cfg(test)]
mod test_splice_database {
    use super::*;

    #[test]
    fn test_splice_database_insert() {
        let mut splice_db = SpliceDatabase::new();
        let splice = splice_db.insert(&[1, 2, 3]);
        assert_eq!(splice.as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn test_splice_database_get() {
        let mut splice_db = SpliceDatabase::new();
        let splice = splice_db.insert(&[1, 2, 3]);
        assert_eq!(splice_db.get(&[1, 2, 3]), Some(splice));
    }

    #[test]
    fn test_splice_database_get_none() {
        let splice_db = SpliceDatabase::new();
        assert_eq!(splice_db.get(&[1, 2, 3]), None);
    }
}

struct TokenIdMap{
    tokenid_map: HashMap<Splice, usize>,
    rankings: Vec<(Splice, Splice)>
}

impl TokenIdMap {
    fn new(splice_db: &mut SpliceDatabase) -> TokenIdMap {
        let mut tokenid_map = HashMap::new();

        // Insert all standard ASCII bytes
        for i in 0..=127u8 {
            let splice = splice_db.insert(&[i]);
            tokenid_map.insert(splice, i as usize);
        }

        TokenIdMap { tokenid_map: tokenid_map, rankings: Vec::new()}
    }

    fn insert(&mut self, pair: (Splice, Splice), merged: Splice){
        let id = self.tokenid_map.len();
        self.tokenid_map.insert(merged, id);
        self.rankings.push(pair);
    }

    fn len(&self) -> usize{
        self.rankings.len()
    }

    fn output_files(self, file_path: &str) -> Result<()> {

        #[derive(Serialize)]
        struct BpeModel {
            vocab: HashMap<String, usize>,
            merges: Vec<(String, String)>,
        }

        // Corpus bytes are ASCII-filtered in build_vocab, so this is always valid UTF-8
        let merges: Vec<(String, String)> = self.rankings
        .iter()
        .map(|(start, next)|
            (
                String::from_utf8_lossy(start.as_slice()).into_owned(),
                String::from_utf8_lossy(next.as_slice()).into_owned(),
            )
        )
        .collect();

        let vocab: HashMap<String, usize> = self.tokenid_map
        .iter()
        .map(|(splice, id)|
            (String::from_utf8_lossy(splice.as_slice()).into_owned(), id.clone()))
        .collect();

        let tokenizer = BpeModel{vocab: vocab, merges: merges};
        let json = serde_json::to_string_pretty(&tokenizer)?;

        std::fs::write(file_path, json)?;

        Ok(())
    }
}

#[cfg(test)]
mod test_token_id_map {
    use super::*;

    #[test]
    fn test_token_id_map_new() {
        let mut splice_db = SpliceDatabase::new();
        let token_id_map = TokenIdMap::new(&mut splice_db);
        assert_eq!(token_id_map.len(), 128);
    }
}

struct WordMap {
    word_map: Vec<WordArena>,
    id_map: HashMap<Splice, usize>
}

impl WordMap {
    fn new()-> WordMap{
        WordMap{
            word_map: Vec::new(),
            id_map: HashMap::new()
        }
    }

    fn add_word(&mut self, word: &[u8], splice_db: &mut SpliceDatabase) {
        let option = self.id_map.get(word);

        match option {
            Some(index) => {
                let arena= &mut self.word_map[index.clone()];
                arena.increment_count();
            },
            None => {
                let index = self.word_map.len();
                let mut arena = WordArena::new(word, index);
                arena.increment_count();

                self.word_map.push(arena);
                self.id_map.insert(splice_db.insert(word), index);
            }
        }
    }

    fn get_arena_by_index_mutable(&mut self, index: usize) -> &mut WordArena{
        &mut self.word_map[index]
    }

    fn get_arena_by_index(&mut self, index: usize) -> &WordArena{
        &self.word_map[index]
    }
}

#[cfg(test)]
mod test_word_map {
    use super::*;
    
    #[test]
    fn test_word_map_add_word() {
        let mut word_map = WordMap::new();
        let mut splice_db = SpliceDatabase::new(); 

        word_map.add_word(&[1, 2, 3], &mut splice_db); 
        assert_eq!(word_map.word_map.len(), 1);
        assert_eq!(word_map.id_map.len(), 1);

        let word_mutable = word_map.get_arena_by_index_mutable(0);
        assert_eq!(word_mutable.word, &[1, 2, 3]);
        assert_eq!(word_mutable.count, 1);
        assert_eq!(word_mutable.id, 0);

        let word = word_map.get_arena_by_index(0);
        assert_eq!(word.word, &[1, 2, 3]);
        assert_eq!(word.count, 1);
        assert_eq!(word.id, 0);
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
struct Token {
    back: usize, // usize::MIN for the there is no back 
    start: usize,
    next: usize, // usize::MAX to indicate there is no next, 
    alive: bool,
}

struct WordArena {
    word: Vec<u8>, // Make it a vec with a fixed capacity
    token_arena: Vec<Token>,
    count: usize,
    id: usize,
}

impl WordArena {
    fn new(word: &[u8], id: usize) -> WordArena {
        let word = word.to_vec();
        let mut token_arena = Vec::with_capacity(word.len());

        for i in 0..(word.len()){
            let back = if i == 0 { usize::MAX } else { i - 1 };
            let next = if i + 1 >= word.len() { usize::MAX } else { i + 1 };

            token_arena.push(Token{back: back, start: i, next: next, alive: true});
        }

        WordArena {
            word: word,
            token_arena: token_arena,
            count: 0,
            id: id
        }
    }

    // There shouldn't be a need to decrement since you can't get rid of a word.
    fn increment_count(&mut self){
        self.count += 1;
    }

    fn merge_next(&mut self, token: Token){
        let mut next = match self.get_next(token.clone()) {
            Some(token) => {token},
            None => {return;}
        };

        let mut start = token;

        start.next = next.next;
        next.alive = false;

        if let Some(mut next_next) = self.get_next(next) {
            next_next.back = start.start;
            self.token_arena[next_next.start] = next_next;
        }

        self.token_arena[start.start] = start;
        self.token_arena[next.start] = next;
    }

    fn get_next(&self, token: Token) -> Option<Token>{
        if token.next == usize::MAX{
            return None;
        }
        Some(self.token_arena[token.next])
    }

    fn get_back(&self, token: Token) -> Option<Token>{
        if token.back == usize::MAX{
            return None;
        }
        Some(self.token_arena[token.back])
    }


    fn _next(&self, next: usize) -> usize{
        if next == usize::MAX {
            return self.word.len();
        }
        next
    }

    fn cmp_from_u8(&self, token: Token, cmp: &[u8]) -> bool{
        let next = self._next(token.next);
        let token = &self.word[token.start..next];
        cmp == token
    }

    fn get_word_splice(&self, index: usize) -> &[u8]{
        let token = &self.token_arena[index];
        let end = self._next(token.next);
        &self.word[token.start..end]
    }
}

impl Index<usize> for WordArena {
    type Output = Token;
    fn index(&self, index: usize) -> &Self::Output {
        &self.token_arena[index]
    }
}

#[cfg(test)]
mod test_word_arena {
    use super::*;

    #[test]
    fn test_word_arena_new() {
        let word_arena = WordArena::new(&[1, 2, 3], 0);
        assert_eq!(word_arena.word, &[1, 2, 3]);
        assert_eq!(word_arena.count, 0);
        assert_eq!(word_arena.id, 0);
        assert_eq!(word_arena.token_arena.len(), 3);
    }
}

// Hashmap stores each token's location
struct LocationMap{
    location_map: HashMap<Splice, Vec<Location>>
}

impl LocationMap{
    fn new() -> LocationMap {
        LocationMap{
            location_map: HashMap::new()
        }
    }

    fn populate_from_arena(&mut self, arena: &WordArena, splice_db: &mut SpliceDatabase) {
        for token in &arena.token_arena{
            if !token.alive{
                continue;
            }

            let start = token.start;
            let end = if token.next == usize::MAX {arena.word.len()} else {token.next};
            let word = &arena.word[start..end];

            let entry_reference;

            if self.location_map.contains_key(word){
                entry_reference = self.location_map.get_mut(word).unwrap();
            } else {
                self.location_map.insert(splice_db.insert(word), Vec::new());
                entry_reference = self.location_map.get_mut(word).unwrap();
            }

            entry_reference.push(Location { word_index:arena.id, arena_token: token.clone(), active: true })
        }
    }

    fn get(&self, token: &Splice) -> &Vec<Location> {
        self.location_map.get(token).unwrap()
    }

    fn get_mut(&mut self, token: &Splice) -> &mut Vec<Location> {
        self.location_map.get_mut(token).unwrap()
    }

    fn insert(&mut self, token: Splice, locations: Vec<Location>) {
        self.location_map.insert(token, locations);
    }
}

#[cfg(test)]
mod test_location_map {
    use super::*;

    #[test]
    fn test_populate_from_arena() {
        let mut location_map = LocationMap::new();
        let word_arena = WordArena::new(&[1, 2, 3], 0);
        let mut splice_db = SpliceDatabase::new(); 
        location_map.populate_from_arena(&word_arena, &mut splice_db);

        assert!(location_map.location_map.contains_key(&splice_db.insert(&[1, 2, 3])));     

        let locations = location_map.get(&splice_db.insert(&[1, 2, 3]));
        assert_eq!(locations.len(), 1);

        assert!(location_map.location_map.contains_key(&[(1 as u8)][..]));
        assert!(location_map.location_map.contains_key(&[(2 as u8)][..]));
        assert!(location_map.location_map.contains_key(&[(3 as u8)][..]));
    }
}

#[derive(Copy, Clone, Debug)]
struct Location{
    word_index: usize,
    arena_token: Token,
    active: bool
}

// Hashmap storing the count of each index
struct PairCountMap {
    pair_count_map: HashMap<(Splice, Splice), usize>
}

impl PairCountMap{
    fn new() -> PairCountMap{
        PairCountMap { pair_count_map: HashMap::new() }
    }

    fn get_mut_count(&mut self, pair: (Splice, Splice)) -> &mut usize{
        self.pair_count_map.entry(pair).or_insert(0)
    }

    fn get_count(&self, pair: &(Splice, Splice)) -> usize{
        self.pair_count_map.get(pair).unwrap().clone()
    }
}

#[cfg(test)]
mod test_pair_count_map {
    use super::*;   
    
    #[test]
    fn test_pair_count_map_get_mut_count() {
        let mut pair_count_map = PairCountMap::new();
        let splice1 = Splice::new(&[1]);
        let splice2 = Splice::new(&[2]);
        let pair = (splice1.clone(), splice2.clone());

        let count_ref = pair_count_map.get_mut_count(pair.clone());
        assert_eq!(*count_ref, 0);

        *count_ref += 1;
        assert_eq!(pair_count_map.get_count(&pair), 1);
        
        let count_ref = pair_count_map.get_count(&pair);
        assert_eq!(count_ref, 1);   
    }
}

struct BestPairQueue {
    priority_queue: BinaryHeap<Pair>
}

impl BestPairQueue {
    fn new() -> BestPairQueue{
        BestPairQueue{
            priority_queue: BinaryHeap::new()
        }
    }

    fn insert(&mut self, pair: (Splice, Splice), count: usize){
        self.priority_queue.push(Pair{pair: pair, count: count});
    }

    fn pair_valid(&self, pair: &Pair, count_map: &PairCountMap) -> bool{
        pair.count == count_map.get_count(&pair.pair)
    }

    fn peek(&mut self, count_map: &PairCountMap) -> Option<&Pair> {
        loop {
            let invalid = match self.priority_queue.peek(){
                Some(peek) => {!self.pair_valid(peek, count_map)}
                None => {return None;}
            };

            if invalid{
                let _ = self.priority_queue.pop();
            } else {
                return self.priority_queue.peek();
            }
        }
    }

    fn pop(&mut self, count_map: &PairCountMap) -> Option<Pair> {
        loop {
            if let Some(pair) = self.priority_queue.pop() {
                if self.pair_valid(&pair, count_map){
                    return Some(pair);
                }
            } else {
                return None;
            }
        }
    }

    fn push(&mut self, pair: Pair){
        self.priority_queue.push(pair);
    }

    fn update(&mut self, pair: (Splice, Splice), count_map: &PairCountMap) {
        let pair_read = &pair;
        let count = count_map.get_count(pair_read);
        self.push(Pair { pair, count })
    }
}

#[cfg(test)]
mod test_best_pair_queue {
    use super::*;

    #[test]
    fn test_peek_removes_invalid_entries_and_pop_returns_valid() {
        let mut queue = BestPairQueue::new();

        let splice1 = Splice::new(&[1]);
        let splice2 = Splice::new(&[2]);

        let pair = (splice1.clone(), splice2.clone());

        let mut count_map = PairCountMap::new();

        // The real count is 10
        *count_map.get_mut_count(pair.clone()) = 10;

        // Insert stale entries (wrong counts)
        queue.insert(pair.clone(), 3);
        queue.insert(pair.clone(), 5);
        queue.insert(pair.clone(), 7);

        // Insert a valid entry
        queue.insert(pair.clone(), 10);

        // peek should automatically remove stale entries
        let peeked = queue.peek(&count_map);

        assert!(peeked.is_some());
        assert_eq!(peeked.unwrap().count, 10);

        // pop should return the valid one
        let popped = queue.pop(&count_map);

        assert!(popped.is_some());
        assert_eq!(popped.unwrap().count, 10);

        // queue should now be empty
        assert_eq!(queue.pop(&count_map), None);
    }
}

#[derive(Debug, Clone, Eq, PartialEq)]
struct Pair {
    pair: (Splice, Splice),
    count: usize
}

impl Ord for Pair {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count.cmp(&other.count)
    }
}

impl PartialOrd for Pair {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub struct BPETrainer {
    token_id_map: TokenIdMap,
    word_id_map: WordMap,
    token_pair_to_count: PairCountMap,
    token_pair_pqueue: BestPairQueue,
    token_to_location: LocationMap,
    splice_database: SpliceDatabase,
}

pub const REGEX_GPT_2: &str =  r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"; 

impl BPETrainer {
    pub fn new(path: &str) -> Result<Self> {
        let mut splice_database = SpliceDatabase::new();
        let token_id_map = TokenIdMap::new(&mut splice_database);

        let mut trainer = Self {
            token_id_map,
            word_id_map: WordMap::new(),
            token_pair_to_count: PairCountMap::new(),
            token_pair_pqueue: BestPairQueue::new(),
            token_to_location: LocationMap::new(),
            splice_database,
        };

        trainer.build_vocab(path)?;
        trainer.setup_maps()?;

        Ok(trainer)
    }

    fn build_vocab(&mut self, path: &str) -> Result<()> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);

        // GPT-2 style pre-tokenization regex
        // Same as the GPT-2 pattern, minus the trailing-whitespace lookahead branch:
        // the `regex` crate doesn't support look-around, and plain `\s+` already covers it.
        let regex = Regex::new(REGEX_GPT_2).unwrap();

        for line in reader.lines() {
            let line = line?;

            let line: String = line
                .chars()
                .filter(|c| c.is_ascii())
                .collect();

            for token in regex.find_iter(&line) {
                // Convert matched text -> ASCII bytes
                let bytes = token.as_str().as_bytes();
                self.word_id_map.add_word(bytes, &mut self.splice_database);
            }
        }

        println!(
            "Vocab building complete. Unique words: {}",
            self.word_id_map.word_map.len()
        );

        Ok(())
    }

    fn setup_maps(&mut self) -> Result<()> {
        // Loops through each word and logs all the tokens in the location
        // And count all pairs
        for arena in &self.word_id_map.word_map {
            self.token_to_location.populate_from_arena(arena, &mut self.splice_database);

            let mut current_index = 0;

            loop {
                let current_token = arena.token_arena[current_index];
                let next_index = current_token.next;

                if next_index == usize::MAX {
                    break;
                }

                let start_splice = self.splice_database.insert(arena.get_word_splice(current_index));
                let next_splice = self.splice_database.insert(arena.get_word_splice(next_index));

                let count = self
                    .token_pair_to_count
                    .get_mut_count((start_splice, next_splice));

                *count += arena.count;

                current_index = next_index;
            }
        }

        // push the initial set of pairs
        for (pair, count) in self.token_pair_to_count.pair_count_map.iter() {
            self.token_pair_pqueue.insert(pair.clone(), count.clone());
        }

        Ok(())
    }

    fn update_pair_count(
        &mut self,
        update_count: usize,
        increment: bool,
        pair: (Splice, Splice),
    ) {
        let count = self.token_pair_to_count.get_mut_count(pair.clone());

        if increment {
            *count += update_count;
        } else {
            *count -= update_count;
        }

        self.token_pair_pqueue
            .update(pair, &self.token_pair_to_count);
    }

    fn update_maps(&mut self) -> Result<bool> {

        let best_pair = match self.token_pair_pqueue.pop(&self.token_pair_to_count) {
            Some(pair) => pair,
            None => {
                return Ok(false);
            }
        };

        let (start, next) = best_pair.pair;
        let merged_bytes = [start.as_slice(), next.as_slice()].concat();
        let merged_token = self.splice_database.insert(&merged_bytes);
        let mut merged_token_location: Vec<Location> = Vec::new();

        // Update the WordMap
        let mut locations= Vec::new(); 
        
        // We swap the super big location mut into the empty locations. This way we can BEAT the borrow checker
        // without a HUGE clone 
        std::mem::swap(&mut locations, self.token_to_location.get_mut(&start));
        
        for loc in locations.iter_mut() {
            if !loc.active {
                continue;
            }

            let arena = self
                .word_id_map
                .get_arena_by_index_mutable(loc.word_index);

            let current_token = arena[loc.arena_token.start];

            if !current_token.alive || arena.get_word_splice(loc.arena_token.start) != start.as_slice() {
                loc.active = false;
                continue;
            }

            let neighbor = match arena.get_next(current_token) {
                Some(neighbor_token) => neighbor_token,
                None => {
                    continue;
                }
            };

            if !arena.cmp_from_u8(neighbor, next.as_slice()) {
                continue;
            }

            arena.merge_next(current_token);

            // The count from (back, start) and (next, next_next) needs to be updated and we need to increment the new one
            // back/next_next may not exist if this merge happened at the start/end of the word
            let back_splice = if current_token.back != usize::MAX {
                Some(self.splice_database.insert(arena.get_word_splice(current_token.back)))
            } else {
                None
            };

            let next_next_splice = if neighbor.next != usize::MAX {
                Some(self.splice_database.insert(arena.get_word_splice(neighbor.next)))
            } else {
                None
            };

            let arena_count = arena.count.clone();

            // Add the new entry to the new hashmap
            merged_token_location.push(Location {
                word_index: loc.word_index,
                // Get the updated entry
                arena_token: arena[loc.arena_token.start],
                active: true,
            });

            // Weird ordering because we need to take all the mutable references out before we can do this

            if let Some(back_splice) = &back_splice {
                // Decrement unused
                self.update_pair_count(
                    arena_count,
                    false,
                    (back_splice.clone(), start.clone()),
                );

                // Increment used
                self.update_pair_count(
                    arena_count,
                    true,
                    (back_splice.clone(), merged_token.clone()),
                );
            }

            if let Some(next_next_splice) = &next_next_splice {
                // Decrement unused
                self.update_pair_count(
                    arena_count,
                    false,
                    (next.clone(), next_next_splice.clone()),
                );

                // Increment used
                self.update_pair_count(
                    arena_count,
                    true,
                    (merged_token.clone(), next_next_splice.clone()),
                );
            }
        }

        // Swap back the memory in place. 
        std::mem::swap(self.token_to_location.get_mut(&start), &mut locations);

        // Register where the newly merged token now lives
        self.token_to_location.insert(merged_token.clone(), merged_token_location);

        // Remove the count for the unmerged pair
        let pair = (start, next);
        let pair_count = self.token_pair_to_count.get_count(&pair);

        self.update_pair_count(pair_count, false, pair.clone());

        // Insert the new token
        self.token_id_map.insert(pair, merged_token);

        Ok(true)
    }

    fn train(&mut self, vocab_size: usize) -> Result<()> {
        let mut valid = true;

        println!("Initiazing training: target vocab_size: {}", vocab_size);
        let start_time = std::time::Instant::now();

        while self.token_id_map.len() <= vocab_size && valid {

            valid = self.update_maps()?;

            println!("Token ID map len epoch: {}", self.token_id_map.len());
        }

        println!("Training took: {:?}", start_time.elapsed());

        Ok(())
    }

    fn output_to_file(self, file_path: &str) -> Result<()>{
        self.token_id_map.output_files(file_path)?;
        Ok(())
    }
}

// TODO tommorrow
// Turn this into a lib 
// Make this multi threaded 
// Test on really really big corpus 

pub fn train_bpe_tokenizer(
    corpus_path: &str, 
    output_path: &str, 
    vocab_size: usize
) -> Result<()> {
    let overall_start = std::time::Instant::now();
    let mut training = BPETrainer::new(corpus_path)?;
    training.train(vocab_size)?;
    training.output_to_file(output_path)?; 
    println!("Total execution took: {:?}", overall_start.elapsed());

    Ok(())
}
