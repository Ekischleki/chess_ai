use std::{error::Error, io::Read, str::FromStr, sync::Arc, time::Duration};

use burn::{
    backend::Autodiff,
    module::Module,
    optim::{AdamConfig, Optimizer},
    prelude::Backend,
    record::{BinFileRecorder, FullPrecisionSettings},
    tensor::{Bool, Tensor, backend::AutodiffBackend},
};
use chess::{ALL_PIECES, Board, BoardStatus, ChessMove, Color, Piece, Square};
use rand::seq::SliceRandom;
use tokio::{
    fs::{File, OpenOptions},
    io::{self, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, BufWriter},
    sync::Mutex,
};

use crate::{
    chess_handler::{
        self,
        policy_mask_creator::{POLICY_SIZE, move_to_policy_index},
        tablebase_lookup::{self, TablebaseResult},
    },
    model::model::{Model, TEMPORAL_BOARDS},
    play::{
        chess_game::ChessGame,
        chess_printer,
        game::{Game, TerminalStatus},
        mcts::{self, Tree},
    },
    training::{
        self,
        selfplay_evaluator::{self, EvalAgentAPI},
    },
};
pub struct SelfPlayer<B: Backend> {
    pub evaluator_api: Arc<Mutex<EvalAgentAPI<B>>>, //Is this even an api? idk 😔
    games: Vec<Tree<ChessGame<B>>>, //OMG YOU HAVE GAMES ON YOUR PHONE???? CAN I PWLAII????
}

impl<B: Backend> SelfPlayer<B> {
    pub fn play_games(self, num: usize) {
        for _ in 0..num {}
    }
}

pub struct TrainSample {
    temporal_buffer: Vec<Board>,
    fifty_counter: u8,
    three_fold_counter: u8,
    policy_distribution: Vec<(ChessMove, f32)>,
    value_target: f32,
}

const BATCH_SIZE: usize = 64;
const GAME_BUFFER_SIZE: usize = 100000;

//The weighted average Q-value is mixed with the actual outcome of the search.
const WINNER_MIXING: f32 = 0.5;

//How fast the value target should fall off when averaging Q values for the target. The higher, the quicker the falloff.
const VALUE_TARGET_FALLOFF: f32 = 0.33;
//Why is this here? I dont know. Deal with it
pub async fn train_from_selfplay<B: AutodiffBackend>(
    file: &str,
    mut model: Model<B>,
    mut skip: usize,
) -> Result<Model<B>, Box<dyn Error>> {
    let mut samples: usize = 0;
    let file = File::open(file).await?;
    let mut buffer = BufReader::new(file);
    let mut rng = rand::rng();
    let mut game_buffer = Vec::with_capacity(GAME_BUFFER_SIZE);
    let mut adam: burn::optim::adaptor::OptimizerAdaptor<burn::optim::Adam, Model<B>, B> =
        AdamConfig::new().init();

    while let Ok(0x69) = buffer.read_u8().await {
        game_buffer.push(TrainSample::from_reader(&mut buffer).await?);

        if skip != 0 {
            skip -= 1;
            game_buffer.clear();
        }

        samples += 1;
        if game_buffer.len() < GAME_BUFFER_SIZE {
            continue;
        }

        game_buffer.shuffle(&mut rng);
        let batch = game_buffer.drain(game_buffer.len() - BATCH_SIZE..);
        model = train_on(batch, model, &mut adam);
    }
    model.clone().save_file(
        "./model.bin",
        &BinFileRecorder::<FullPrecisionSettings>::new(),
    );
    println!("Trained on {} samples", samples);
    while game_buffer.len() >= BATCH_SIZE {
        let batch = game_buffer.drain(game_buffer.len().saturating_sub(BATCH_SIZE)..);
        model = train_on(batch, model, &mut adam);
    }
    model.clone().save_file(
        "./model.bin",
        &BinFileRecorder::<FullPrecisionSettings>::new(),
    );

    Ok(model)
}

pub fn train_on<B: AutodiffBackend>(
    train_samples: impl Iterator<Item = TrainSample>,
    mut model: Model<B>,
    adam: &mut burn::optim::adaptor::OptimizerAdaptor<burn::optim::Adam, Model<B>, B>,
) -> Model<B> {
    let (input, target): (Vec<_>, Vec<_>) = train_samples.map(|s| s.to_tensors()).unzip();

    let (position_tensors, policy_mask_tensors) = input.into_iter().unzip();
    let position_tensor_batch = Tensor::stack(position_tensors, 0);
    let policy_mask_batch = Tensor::stack(policy_mask_tensors, 0);

    let (policy_vectors, value_scalars) = target.into_iter().unzip();

    let policy_vector_batch = Tensor::stack(policy_vectors, 0);
    let value_scalar_batch = Tensor::stack(value_scalars, 0);

    let train_output = model.step(
        position_tensor_batch,
        policy_mask_batch,
        value_scalar_batch,
        policy_vector_batch,
    );
    model = adam.step(0.00005, model, train_output.grads);
    println!(
        "Value loss {}, policy loss {}",
        train_output.item.0, train_output.item.1
    );
    model
}

impl TrainSample {
    ///Creates Position tensor, policy mask, policy vector and value target for your 🫵 convenient use in evaluating the network :3
    pub fn to_tensors<B: Backend>(
        &self,
    ) -> (
        (Tensor<B, 3>, Tensor<B, 1, Bool>),
        (Tensor<B, 1>, Tensor<B, 1>),
    ) {
        //I should stop having this code be fragmented across multiple different functions to assure I dont fuck anything up
        //Oh well

        let fifty_counter = self.fifty_counter as f32 / 50.0;
        let rep_counter = (self.three_fold_counter - 1) as f32 / 3.0;

        let mut position_tensors = Vec::with_capacity(TEMPORAL_BOARDS);
        for tb in &self.temporal_buffer {
            let position_tensor = Tensor::<B, 3>::from(
                chess_handler::state_to_vec::state_to_tensor(&tb, rep_counter, fifty_counter),
            );
            position_tensors.push(position_tensor);
        }

        let position_tensor = Tensor::<B, 3>::cat(position_tensors, 0);

        let policy_mask =
            Tensor::<B, 1, Bool>::from(chess_handler::policy_mask_creator::create_policy_mask(
                &self.temporal_buffer.last().unwrap(),
            ));

        let mut policy_vector = vec![0.0; POLICY_SIZE];

        //Little sanity check to assure policy distribution adds up to 1
        let mut sum = 0.0;
        for (m, p) in &self.policy_distribution {
            sum += *p;
            let move_idx = move_to_policy_index(m);
            policy_vector[move_idx] = *p;
        }
        //Im sure theres a better way to do this
        if !(0.9999..1.0001).contains(&sum) {
            for p in &mut policy_vector {
                *p /= sum;
            }
        }

        let win_scalar = vec![self.value_target as f32];

        (
            (position_tensor, policy_mask),
            (
                policy_vector.as_slice().into(),
                win_scalar.as_slice().into(),
            ),
        )
    }

    pub async fn from_reader(
        stream: &mut (impl AsyncReadExt + Unpin),
    ) -> Result<Self, Box<dyn Error>> {
        //Were not matching the header here, since we match it in the list parsing function to check whether the buffer is empty already
        //if stream.read_u8().await? != 0x69 {
        //    return Err("Sample header didnt match".into())
        //}

        let mut temporal_buffer = Vec::with_capacity(TEMPORAL_BOARDS);

        for _ in 0..TEMPORAL_BOARDS {
            let position_bytes = stream.read_u16().await?;
            let mut position_buffer = vec![0; position_bytes as usize];
            stream.read_exact(&mut position_buffer).await?;

            let position = String::from_utf8(position_buffer)?;

            let position = Board::from_str(&position).unwrap();

            temporal_buffer.push(position);
        }

        let last_board = temporal_buffer.last().unwrap();

        let policy_distribution_len = stream.read_u16().await? as usize;

        let mut policy_distribution = Vec::with_capacity(policy_distribution_len);

        for _ in 0..policy_distribution_len {
            let source = stream.read_u8().await?;
            let dest = stream.read_u8().await?;
            let promotion = stream.read_u8().await?;
            let promotion = match promotion {
                0 => None,
                _ => Some(ALL_PIECES[(promotion - 1) as usize]),
            };
            let m = unsafe { ChessMove::new(Square::new(source), Square::new(dest), promotion) };
            assert!(last_board.legal(m));
            let policy = stream.read_f32().await?;
            policy_distribution.push((m, policy));
        }
        let winner = stream.read_i8().await?;

        let winner = if winner == 69 {
            //Indicate version change to float value target
            stream.read_f32().await?
        } else {
            winner as f32
        };

        let three_fold_counter = stream.read_u8().await?;
        let fifty_counter = stream.read_u8().await?;

        //for b in &temporal_buffer {
        //    println!("-----");
        //    println!("Fifty: {fifty_counter}, three fold {three_fold_counter}");
        //    chess_printer::print_board(b, false);
        //}
        //println!("Winner: {}", winner);

        Ok(Self {
            temporal_buffer,
            policy_distribution,
            value_target: winner,
            fifty_counter,
            three_fold_counter,
        })
    }
    pub async fn write_to(&self, stream: &mut (impl AsyncWrite + Unpin)) -> Result<(), io::Error> {
        //Train Sample header ;3
        stream.write_i8(0x69).await?;

        for position in &self.temporal_buffer {
            let position_string = position.to_string();
            let position_bytes = position_string.as_bytes();

            stream.write_u16(position_bytes.len() as u16).await?;
            stream.write_all(position_bytes).await?;
        }

        //I think the maximum number of chess move on a board is 400? we should def be good with 2^16 tho
        stream
            .write_u16(self.policy_distribution.len() as u16)
            .await?;
        for (m, policy) in &self.policy_distribution {
            stream.write_u8(m.get_source().to_int()).await?;
            stream.write_u8(m.get_dest().to_int()).await?;
            let promotion_index = match m.get_promotion() {
                None => 0,
                Some(p) => p.to_index() as u8 + 1, //We could in theory drop the + 1 since index 0 is reserved for pawn pieces and you cant promote to a pawn
            };
            stream.write_u8(promotion_index).await?;
            stream.write_f32(*policy).await?;
        }
        stream.write_i8(69).await?; // Indicator for new value target system
        stream.write_f32(self.value_target).await?;
        stream.write_u8(self.three_fold_counter).await?;

        stream.write_u8(self.fifty_counter).await?;

        Ok(())
    }
}

//Early games are mostly random play, so we wanna keep processing time rather low, since with optimal play we'll never reach these configurations anyways
const EARLY_MCTS_ROUNDS: usize = 400;
//10;

const MCTS_ROUNDS: usize = 400;
//10;

pub fn temperature_scheduler(plies: usize) -> f32 {
    (2.0 / (1.0 + (0.7 * plies as f32 - 20.0).exp())).max(0.2) - 0.2
}

pub fn play_path(path: &str, threads: usize, concurrent_games: usize, sample_size: usize) {
    let device = burn::backend::wgpu::WgpuDevice::default();
    let model = Model::<burn::backend::Wgpu>::new(&device);
    let model = model
        .load_file(
            path,
            &BinFileRecorder::<FullPrecisionSettings>::new(),
            &device,
        )
        .unwrap();
    start_selfplay(threads, concurrent_games, model, sample_size);
}

pub fn learn_path(model_path: &str, selfplay_path: &str, skip: usize) {
    let device = burn::backend::wgpu::WgpuDevice::default();
    let ai = Model::<Autodiff<burn::backend::Wgpu>>::new(&device);
    let model = ai
        .load_file(
            model_path,
            &BinFileRecorder::<FullPrecisionSettings>::new(),
            &device,
        )
        .unwrap();
    let pool = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();

    pool.block_on(async {
        train_from_selfplay(selfplay_path, model, skip)
            .await
            .unwrap();
    });
}

pub fn root_to_train_sample<B: Backend>(
    tree: &training::mcts::Tree<ChessGame<B>>,
) -> Option<TrainSample> {
    let root = tree.root();
    let root = root.read().unwrap();

    let q_value = root.value;

    let old_root_game = root.game.clone();

    let mut game_buffer = old_root_game.temporal_buffer.to_vec();
    game_buffer.push(old_root_game.board);

    //println!("50 move counter: {}, 3 fold counter: {}", old_root_game.fifty_move_counter, old_root_game.get_three_fold_count());
    //chess_printer::print_board(&old_root_game.board);
    //println!("------------------------");

    if root.children.is_none() {
        eprintln!("Root didn't have any children.");
        None
    } else {
        let root_visits = root.visits as f32;
        let policy_distribution = root
            .children
            .as_ref()
            .unwrap()
            .iter()
            .map(|c| {
                let c = c.read().unwrap();
                (
                    c.node.read().unwrap().game.m.unwrap(),
                    c.visit_count as f32 / root_visits,
                )
            })
            .collect();

        let fifty_counter = old_root_game.fifty_move_counter;
        let three_fold_counter = old_root_game.get_three_fold_count();

        Some(TrainSample {
            temporal_buffer: game_buffer,
            policy_distribution,
            value_target: q_value,
            fifty_counter,
            three_fold_counter,
        })
    }
}

pub async fn play_game<B: Backend>(api: Arc<Mutex<EvalAgentAPI<B>>>) -> Vec<TrainSample> {
    let mut res = Vec::with_capacity(10);
    let mut game = Board::default();
    let mut tree =
        training::mcts::Tree::new(ChessGame::<B>::new_base(game, [game; TEMPORAL_BOARDS - 1]));
    let mut half_moves = 0;
    //overwrite win in perspective of white
    let mut overwrite_win_white = None;
    while tree.root().read().unwrap().game.is_terminal() == TerminalStatus::Ongoing
        && overwrite_win_white.is_none()
    {
        let temperature = temperature_scheduler(half_moves);
        let next_board = tree
            .run_rounds(
                if half_moves < 15 {
                    EARLY_MCTS_ROUNDS
                } else {
                    MCTS_ROUNDS
                },
                api.clone(),
                temperature,
            )
            .await
            .unwrap();

        if let Some(s) = root_to_train_sample(&tree) {
            res.push(s);
        }

        let next_chess_game = next_board.game.to_owned();
        game = next_chess_game.board;
        tree.move_onto(next_chess_game.clone());

        //We dont wanna cut off the training data too early, so the model learns to play somewhat well in 7 piece positions, down to five piece, after which we can simply cut it of
        if game.combined().0.count_ones() <= 3 {
            println!("Tablebase lookup viable");
            match tablebase_lookup::query_tablebase(&game.to_string()).await {
                Ok(TablebaseResult::Win) => {
                    overwrite_win_white = Some(if game.side_to_move() == Color::White {
                        1
                    } else {
                        -1
                    });
                    break;
                }
                Ok(TablebaseResult::Loss) => {
                    overwrite_win_white = Some(if game.side_to_move() == Color::White {
                        -1
                    } else {
                        1
                    });
                    break;
                }
                Ok(TablebaseResult::Draw) => {
                    overwrite_win_white = Some(0);
                    break;
                }
                Err(e) => {
                    println!("Tablebase lookup errored: {e}")
                }
                _ => {
                    println!("Failed evaluating tablebase")
                }
            }
        }

        half_moves += 1;
    }

    //We now need to fix the winner
    let winner_white = match overwrite_win_white {
        Some(s) => s,
        None => match game.status() {
            //1 if White won, -1 if black won, 0 if it was a draw
            BoardStatus::Checkmate => {
                if game.side_to_move() == Color::White {
                    -1
                } else {
                    1
                }
            }
            _ => 0,
        },
    } as f32;
    let mut q_value_buffer = winner_white;
    for game in res.iter_mut().rev() {
        let black_inverse = if game.temporal_buffer.last().unwrap().side_to_move() == Color::Black {
            -1.0
        } else {
            1.0
        };

        let white_q_value = game.value_target * black_inverse;

        q_value_buffer =
            VALUE_TARGET_FALLOFF * white_q_value + (1.0 - VALUE_TARGET_FALLOFF) * q_value_buffer;

        let value_target =
            (WINNER_MIXING * winner_white + (1.0 - WINNER_MIXING) * q_value_buffer) * black_inverse;

        println!(
            "Learn target: {value_target}, white won: {winner_white}, white q value {white_q_value}"
        );
        chess_printer::print_board(game.temporal_buffer.last().unwrap(), false);
        println!("-------------");
        game.value_target = value_target
    }
    println!("Finished game");
    res
}

pub fn start_selfplay<B: Backend>(
    threads: usize,
    concurrent_games: usize,
    model: Model<B>,
    sample_size: usize,
) {
    //Two threads, sitting in a hot tub, five feet apart cus theyre not gay
    let pool = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(threads)
        .enable_all()
        .build()
        .unwrap();
    let (selfplay_evaluator, api) = selfplay_evaluator::EvaluationAgent::new(model);
    pool.spawn(selfplay_evaluator.run());

    //let games = vec![];
    let mut tasks = Vec::with_capacity(threads);
    for _ in 0..concurrent_games {
        tasks.push(pool.spawn(play_game(api.clone())));
    }

    pool.block_on(async {
        let mut total_collected = 0;
        let file_handle = OpenOptions::new()
            .write(true)
            .append(true)
            .create(true)
            .open("./selfplay.data")
            .await
            .unwrap();
        let mut writer = BufWriter::new(file_handle);
        loop {
            tokio::time::sleep(Duration::from_millis(500)).await;
            let mut train_results = vec![];
            let mut distilled_tasks = Vec::with_capacity(tasks.len()); //We distill still running tasks and replace finished ones by new tasks 
            for task in tasks {
                if task.is_finished() {
                    //Collect training data and respawn task
                    match task.await {
                        Ok(mut o) => train_results.append(&mut o),
                        Err(e) => println!("Training sample failed to generate: {e}"),
                    }
                    if sample_size > total_collected {
                        distilled_tasks.push(pool.spawn(play_game(api.clone())));
                    } else {
                        println!("Sample goal reached, not respawning task.")
                    }
                } else {
                    distilled_tasks.push(task);
                }
            }
            tasks = distilled_tasks;

            //We have collected our training data, it is time to write it to disk so we dont fill up our memory too much

            total_collected += train_results.len();
            if !train_results.is_empty() {
                println!(
                    "Collected {} samples. {} This session",
                    train_results.len(),
                    total_collected
                );
            }
            for res in train_results {
                if let Err(e) = res.write_to(&mut writer).await {
                    println!("Couldn't write training sample to file: {e}")
                }
            }
            if let Err(e) = writer.flush().await {
                println!("Couldn't flush writer: {e}")
            }
            if tasks.len() == 0 {
                println!("All games finished and samples completed. Exiting");
                api.lock().await.shutdown = true;
                return;
            }
        }
    });
}
