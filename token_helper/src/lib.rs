//This library contains a bunch of helper modules for tokenization 

pub mod splice; 
pub mod wordarena;
pub const REGEX_GPT_2: &str =  r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+"; 