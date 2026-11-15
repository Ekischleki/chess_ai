use std::{str::FromStr, time::Duration};

use chess::{Board, MoveGen};
use stockfish::{EngineOutput, EvalType, Stockfish};

use crate::{
    chess_handler::policy_mask_creator::{POLICY_SIZE, move_to_policy_index},
    play::gaming_manager::GamingManager,
};

pub fn create_games() {
    let manager = GamingManager::new("./modelStockfish.bin");
    manager.runtime().spawn(|| async {});
}

pub fn eval_stockfish(board: Board, stockfish: &mut Stockfish) -> (f32, [f32; POLICY_SIZE]) {
    stockfish.set_fen_position(&board.to_string()).unwrap();
    stockfish.set_depth(15);
    let value = output_to_value(stockfish.go().unwrap()).tanh();

    let mut policy_vector = [f32::NEG_INFINITY; POLICY_SIZE];

    stockfish.set_depth(14);
    for m in MoveGen::new_legal(&board) {
        let result_pos = board.make_move_new(m);
        stockfish.set_fen_position(&result_pos.to_string()).unwrap();
        let policy_eval = stockfish.go().unwrap();
        policy_vector[move_to_policy_index(&m)] = output_to_value(policy_eval);
    }

    softmax(&mut policy_vector);

    (value, policy_vector)
}

fn softmax(xs: &mut [f32]) {
    if xs.is_empty() {
        return;
    }

    // Find maximum for numerical stability.
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    // Exponentiate and compute sum.
    let mut sum = 0.0f32;
    for x in xs.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }

    // Normalize.
    for x in xs.iter_mut() {
        *x /= sum;
    }
}

fn output_to_value(output: EngineOutput) -> f32 {
    let eval = output.eval();
    match eval.eval_type() {
        EvalType::Mate =>
        //Further away checkmates become less impressive
        {
            ((100 - eval.value().abs().min(25)) * eval.value().signum()) as f32
        }

        EvalType::Centipawn => eval.value() as f32 * 0.75,
    }
}
