use burn::{backend::{wgpu, Autodiff}, module::Module, optim::{AdamConfig, Optimizer}, record::{BinFileRecorder, FullPrecisionSettings}, tensor::Tensor};
use chess::Color;
use rand::seq::SliceRandom;

use crate::{chess_handler::{self, load_db::GameStream, policy_mask_creator::POLICY_SIZE}, model};

const BATCH_SIZE: usize = 128; //Shouldnt be less than 32 to avoid BatchNorm to become unstable
type B = Autodiff<burn::backend::Wgpu>;
pub fn train_from_db(db_path: &str, model_path: Option<&str>) {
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
            Err(e) => {
                eprintln!("Error reading game: {}", e);
                continue;
            }
            Ok(Some(game_item)) => {
                game_item
            }
        };
        if game_item.mean_elo < 2900 {
            continue; // Skip games with low elo for training
        }
        //To have a more diverse batch, we sample positions from multiple games
        if position_buffer.len() < 5000 {
            let outcome = match game_item.result {
                chess_handler::load_db::GameResult::WhiteWin => 1.0,
                chess_handler::load_db::GameResult::BlackWin => -1.0,
                chess_handler::load_db::GameResult::Draw => 0.0,
            };
            for (b, m) in game_item.moves {
                position_buffer.push((b, m, outcome * if b.side_to_move() == Color::White { 1.0 } else { -1.0 }));
            }
            continue;
        }
        position_buffer.shuffle(&mut rng);

        let batch = position_buffer.drain(position_buffer.len() - BATCH_SIZE..);
        let (input_batch, target_batch): (Vec<_>, Vec<_>) = batch.map(|(board, m, outcome)| {
            let policy_mask = chess_handler::policy_mask_creator::create_policy_mask(&board);
            let input_tensor: Tensor<B, 3> = chess_handler::state_to_vec::state_to_tensor(&board, 0.0, 0.0).into();
            let m = chess_handler::policy_mask_creator::move_to_policy_index(&m);
            let policy_mask_tensor = burn::tensor::Tensor::<Autodiff<burn::backend::Wgpu>, 1, burn::tensor::Bool>::from(policy_mask);
            let value_target_tensor = Tensor::<B, 1>::from([outcome]);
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
        if batches % 1000 == 0 {
            model.clone().save_file("model", &BinFileRecorder::<FullPrecisionSettings>::new());
        }
        if batches > 6000000 / 128 {
            break;
        }
    }
    model.save_file("model", &BinFileRecorder::<FullPrecisionSettings>::new());
    train_from_db(db_path, Some("model.bin"));
}