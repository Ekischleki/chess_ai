#![recursion_limit = "256"]

use burn::train;
pub mod model;
pub mod chess_handler;
pub mod training;
pub mod play;

fn main() {
    training::train::train_from_db("/home/eki/legalstuff/database/lichess_db_standard_rated_2025-01.pgn.zst", Some("model.bin"));
    play::play::play_path("model.bin");
}
