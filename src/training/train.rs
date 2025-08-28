use std::collections::{HashMap, HashSet, VecDeque};

use burn::{backend::{wgpu, Autodiff}, module::Module, optim::{AdamConfig, Optimizer}, record::{BinFileRecorder, FullPrecisionSettings}, tensor::Tensor};
use chess::{Board, BoardStatus, ChessMove, Color, Game, Piece};
use rand::{seq::SliceRandom, Rng};

use crate::{chess_handler::{self, load_db::GameStream, policy_mask_creator::POLICY_SIZE}, model::{self, model::TEMPORAL_BOARDS}, play::chess_printer};

const BATCH_SIZE: usize = 64; //Shouldnt be less than 32 to avoid BatchNorm to become unstable
type B = Autodiff<burn::backend::Wgpu>;

struct Position {
    pub temporal_buffer: Vec<Board>,
    pub made_move: ChessMove,
    pub value: f32,
    pub fifty_move_counter: usize,
    pub three_fold_counter: usize,
}

pub fn train_from_db(db_path: &str, model_path: Option<&str>) {
    let default_board = Board::default();
    let mut batches = 0;
    let device = wgpu::WgpuDevice::default();
    let mut game_stream = GameStream::new(db_path).unwrap();
    let mut model = model::model::Model::<B>::new(&device);
    if let Some(p) = model_path {
        model = model.load_file(p, &BinFileRecorder::<FullPrecisionSettings>::new(), &device).unwrap();
    }
    let mut optimizer = AdamConfig::new().init();
    let mut position_buffer = Vec::new();
    let mut rng = rand::rng();
    loop {
        let game_item = match game_stream.read_game() {
            Ok(None) => break, // End of stream
            Err(_) => {
                //eprintln!("Error reading game: {}", e);
                continue;
            }
            Ok(Some(game_item)) => {
                game_item
            }
        };
        if game_item.mean_elo < 1500 {
            continue;
        }
        //println!("{:?}, {:?}, {}", game_item.end_position.status(), game_item.end_position.side_to_move(), game_item.end_position.to_string());
        //chess_printer::print_board(&game_item.end_position);
        if game_item.base_time < 500 || !game_item.termination_normal || (game_item.moves.len() < 10 && game_item.end_position.status() != BoardStatus::Checkmate) {
            continue; // Too fast games tend to be lower quality, and we dont want to train on games that ended due to too low time since that may confuse the network
        }
        //chess_printer::print_board(&game_item.end_position);
        //To have a more diverse batch, we sample positions from multiple games
        if position_buffer.len() < 5000 {
            let outcome = match game_item.result {
                chess_handler::load_db::GameResult::WhiteWin => 1.0,
                chess_handler::load_db::GameResult::BlackWin => -1.0,
                chess_handler::load_db::GameResult::Draw => 0.0,
            };
            let mut temporal_buffer = VecDeque::with_capacity(8);
            let mut encountered_boards = HashMap::new();
            let mut fifty_move_counter = 0;
            for _ in 0..TEMPORAL_BOARDS {
                temporal_buffer.push_front(default_board.clone());
            }
            for (b, m) in game_item.moves {

                fifty_move_counter += 1;
                //We pushed a pawn or we moved to a occupied square, capturing it
                if b.piece_on(m.get_source()) == Some(Piece::Pawn) || b.piece_on(m.get_dest()).is_some() {
                    fifty_move_counter = 0;
                }

                let mut encountered = encountered_boards.entry(b.get_hash()).or_insert(0);
                *encountered += 1;
                temporal_buffer.push_back(b);
                temporal_buffer.pop_front();
                let position = Position {
                    three_fold_counter: *encountered,
                    temporal_buffer: temporal_buffer.iter().cloned().collect::<Vec<Board>>(),
                    made_move: m,
                    value: outcome * if b.side_to_move() == Color::White { 1.0 } else { -1.0 },
                    fifty_move_counter,
                };
                position_buffer.push(position);
            }
            continue;
        }
        position_buffer.shuffle(&mut rng);
        /*
        for (buf, mov, eval) in &position_buffer {
            for p in buf {
                chess_printer::print_board(p);
            }
            println!("Eval: {eval}, mov {}", mov.to_string());
            println!("--------------------------")
        } */
        let batch = position_buffer.drain(position_buffer.len() - BATCH_SIZE..);
        let (input_batch, target_batch): (Vec<_>, Vec<_>) = batch.map(|position| {


            let policy_mask = chess_handler::policy_mask_creator::create_policy_mask(&position.temporal_buffer.last().unwrap());
            let input_tensors: Vec<Tensor<B, 3>> = position.temporal_buffer.iter().map(|b| chess_handler::state_to_vec::state_to_tensor(&b, (position.three_fold_counter - 1) as f32 / 2.0, (position.fifty_move_counter as f32) / 50.0).into()).collect();
            let input_tensor =  Tensor::<B, 3>::cat(input_tensors, 0);
            let m = chess_handler::policy_mask_creator::move_to_policy_index(&position.made_move);
            let policy_mask_tensor = burn::tensor::Tensor::<Autodiff<burn::backend::Wgpu>, 1, burn::tensor::Bool>::from(policy_mask);
            let value_target_tensor = Tensor::<B, 1>::from([position.value]);
            let mut policy_target = [0.0; POLICY_SIZE];
            policy_target[m] = 1.0;
            let policy_target_tensor = Tensor::<B, 1>::from(policy_target);
            ((input_tensor, policy_mask_tensor), (value_target_tensor, policy_target_tensor))
        }).unzip();
        let (input_state_tensors, policy_mask_tensors): (Vec<_>, Vec<_>) = input_batch.into_iter().unzip();
        let (value_head_targets, policy_head_targets): (Vec<_>, Vec<_>) = target_batch.into_iter().unzip();

        let input_state_batch: Tensor<B, 4> = Tensor::stack(input_state_tensors, 0);
        let policy_mask_batch: Tensor<B, 2, burn::tensor::Bool> = Tensor::stack(policy_mask_tensors, 0);
        let value_head_target_batch: Tensor<B, 2> = Tensor::stack(value_head_targets, 0);
        let policy_head_target_batch: Tensor<B, 2> = Tensor::stack(policy_head_targets, 0);

        let training_output = model.step(input_state_batch, policy_mask_batch, value_head_target_batch, policy_head_target_batch);
        println!("Batch: {batches}, value loss: {:.5}\t policy loss: {:.5}\t total loss: {:.5}", training_output.item.0, training_output.item.1, training_output.item.0 + training_output.item.1);
        let grads = training_output.grads;
        model = optimizer.step(0.00005, model, grads);
        batches += 1;
        if batches % 100 == 0 {
            model.clone().save_file("model", &BinFileRecorder::<FullPrecisionSettings>::new()).expect("Couldn't save model");
        }
        
    }
    model.save_file("model", &BinFileRecorder::<FullPrecisionSettings>::new()).expect("Couldn't save model");
    train_from_db(db_path, Some("model.bin"));
}