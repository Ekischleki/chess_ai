use std::{
    collections::VecDeque,
    io::stdin,
    str::FromStr,
    sync::{Arc, Mutex},
    thread::{self},
    time::Duration,
};

use burn::{
    module::Module,
    prelude::Backend,
    record::{BinFileRecorder, FullPrecisionSettings},
};
use chess::{Board, ChessMove, Color};

use crate::{
    model::model::{Model, TEMPORAL_BOARDS},
    play::{
        chess_game::ChessGame,
        chess_printer,
        idle_evaluator::{IdleEval, IdleEvalAPI},
        mcts,
    },
};

pub fn make_tree_ai_move<B: Backend>(
    temporal_board_buffer: &mut VecDeque<Board>,
    game: &Board,
    eval_api: &Arc<Mutex<IdleEvalAPI<ChessGame<B>>>>,
) {
    let vec = temporal_board_buffer.iter().cloned().collect::<Vec<_>>();
    let node = ChessGame::new_base(game.clone(), vec.try_into().unwrap());
    {
        //Send message to api
        let mut eval_api = eval_api.lock().unwrap();
        eval_api.play_move = Some(node)
    }
    //Wait until message has been acknowledged
    let old_root;
    loop {
        thread::sleep(Duration::from_secs_f64(0.25));
        let eval_api = eval_api.lock().unwrap();
        if eval_api.play_move.is_none() {
            old_root = eval_api
                .old_root
                .as_ref()
                .expect("Old root node wasn't provided by remote thread")
                .clone();
            break;
        }
        if let Some(e) = eval_api.error.as_ref() {
            panic!("{}", e);
        }
    }

    temporal_board_buffer.pop_front();
    temporal_board_buffer.push_back(old_root.board);
}

pub fn give_best_ai_response<B: Backend>(
    board: &Board,
    eval_api: &Arc<Mutex<IdleEvalAPI<ChessGame<B>>>>,
) -> ChessMove {
    println!("Evaluating ai");
    {
        //Send message to api
        let mut eval_api = eval_api.lock().unwrap();
        eval_api.provide_move = true;
    }
    //Wait until message has been acknowledged
    let played_move;
    loop {
        thread::sleep(Duration::from_secs_f64(0.25));
        let mut eval_api = eval_api.lock().unwrap();
        if let Some(m) = eval_api.m.take() {
            played_move = m.m.unwrap();
            break;
        }
        if let Some(e) = eval_api.error.as_ref() {
            panic!("{}", e);
        }
    }
    return played_move;
    let new_board = board.make_move_new(played_move.clone());
    println!(
        "Do you accept following move: {}, (Y/Alt move)",
        played_move.to_string()
    );
    chess_printer::print_board(&new_board, new_board.side_to_move() != Color::Black);

    let mut input_buffer = String::new();

    loop {
        input_buffer.clear();
        stdin()
            .read_line(&mut input_buffer)
            .expect("Couldnt read input buffer");
        match input_buffer.trim().to_lowercase().as_str() {
            "y" => return played_move,
            _ => match ChessMove::from_san(board, &input_buffer) {
                Ok(m) => {
                    return m;
                }
                Err(_e) => {
                    println!("Invalid move");
                }
            },
        }
    }
}

pub fn get_move(board: &Board) -> ChessMove {
    println!("Your turn! Current board:\n{}", board.to_string());
    chess_printer::print_board(&board, board.side_to_move() != Color::Black);
    let mut input = String::new();
    loop {
        std::io::stdin()
            .read_line(&mut input)
            .expect("Failed to read line");
        let m = input.trim();
        let m = ChessMove::from_san(&board, m);
        match m {
            Ok(o) => return o,
            Err(_) => {
                println!("Invalid move");
                input.clear();
            }
        }
    }
}

pub fn play_ai<B: Backend>(ai: Model<B>) {
    let mut input_buffer = String::new();
    println!("Enter fen board string or leave empty to use default position:");
    std::io::stdin()
        .read_line(&mut input_buffer)
        .expect("Failed to read line");
    let input_buffer = input_buffer.trim();
    let mut game = if input_buffer.is_empty() {
        Board::default()
    } else if let Ok(board) = Board::from_str(input_buffer) {
        board
    } else {
        println!("Invalid FEN string, using default position.");
        return;
    };

    let mut input_buffer = String::new();
    println!("Are you playing as white or black? (w/b)");
    std::io::stdin()
        .read_line(&mut input_buffer)
        .expect("Failed to read line");
    let is_white = input_buffer.trim().eq_ignore_ascii_case("w");
    let mut temporal_board_buffer = VecDeque::new();
    for _ in 0..7 {
        temporal_board_buffer.push_back(Board::default());
    }

    let idle_evaluator_api = Arc::new(Mutex::new(IdleEvalAPI::<ChessGame<B>>::default()));
    let thread_eval_api = idle_evaluator_api.clone();
    let _evaluator = thread::spawn(move || {
        let tree = mcts::Tree::new(ChessGame::new_base(
            game.clone(),
            [game; TEMPORAL_BOARDS - 1],
        ));
        let eval = IdleEval::new(tree, ai, thread_eval_api);
        eval.start_eval();
    });

    if game.side_to_move() == Color::White && !is_white
        || game.side_to_move() == Color::Black && is_white
    {
        let best_move = give_best_ai_response(&game, &idle_evaluator_api);
        game = game.make_move_new(best_move);
    }
    //let m = ChessMove::from_san(&game, "e4").unwrap();
    //game = game.make_move_new(m);
    loop {
        let m = get_move(&game);
        game = game.make_move_new(m);
        make_tree_ai_move(&mut temporal_board_buffer, &game, &idle_evaluator_api);
        //Let remote catch up to the newest position
        thread::sleep(Duration::from_secs_f64(1.0));

        temporal_board_buffer.pop_front();
        temporal_board_buffer.push_back(game);

        let best_move = give_best_ai_response(&game, &idle_evaluator_api);
        game = game.make_move_new(best_move);
    }
}

pub fn play_path(path: &str) {
    let device = burn::backend::wgpu::WgpuDevice::default();
    let ai = Model::<burn::backend::Wgpu>::new(&device);
    let ai = ai
        .load_file(
            path,
            &BinFileRecorder::<FullPrecisionSettings>::new(),
            &device,
        )
        .unwrap();
    play_ai(ai);
}
