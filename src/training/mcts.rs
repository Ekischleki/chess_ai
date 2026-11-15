//I was too lazy to let mcts be generically batchable, so I copied and adjusted it (Call it rapid prototyping :P)

use std::sync::{Arc, RwLock};

use burn::{
    prelude::Backend,
    tensor::{Bool, ElementComparison, Tensor},
};
use rand::Rng;
use rand_distr::Distribution;
use tokio::sync::Notify;

use crate::{
    chess_handler::{self, state_to_vec::state_to_tensor},
    model::model::TEMPORAL_BOARDS,
    play::{
        chess_game::ChessGame,
        game::{Game, TerminalStatus},
    },
    training::selfplay_evaluator::{EvalAgentAPI, EvalHandle},
};

pub struct Tree<G: Game + Send> {
    root_node: Arc<RwLock<Node<G>>>,
}

const C_PUCT: f32 = 3.0;

pub fn dirichlet(alpha: f32, size: usize) -> Vec<f32> {
    let mut rng = rand::rng();
    let gamma = rand_distr::Gamma::new(alpha, 1.0).unwrap();

    // Sample from Gamma for each component
    let mut samples: Vec<f32> = (0..size).map(|_| gamma.sample(&mut rng) as f32).collect();

    // Normalize
    let sum: f32 = samples.iter().sum();
    for s in &mut samples {
        *s /= sum;
    }

    samples
}

pub struct SampleInf<B: Backend> {
    pub game: ChessGame<B>,
    pub w: f64,
}

const DIRICHLET_ALPHA: f32 = 2.0;

//How much random noise vs actual policy the policy at the root node should be. Higher mixing leads to more exploration
const NOISE_MIXING: f32 = 0.05;

impl<B: Backend> Tree<ChessGame<B>> {
    pub fn move_onto(&mut self, game: ChessGame<B>) -> bool {
        let root = self.root_node.read().unwrap();
        let found_node;
        match &root.children {
            None => {
                drop(root);
                self.root_node = Arc::new(RwLock::new(Node {
                    game,
                    value: 0.0,
                    visits: 0,
                    terminal_status: TerminalStatus::Ongoing,
                    children: None,
                }));
                found_node = false;
            }
            Some(c) => match c
                .iter()
                .filter(|f| f.read().unwrap().node.read().unwrap().game.eq(&game))
                .next()
                .cloned()
            {
                Some(s) => {
                    drop(root);
                    self.root_node = s.read().unwrap().node.to_owned();
                    found_node = true
                }
                None => {
                    drop(root);
                    self.root_node = Arc::new(RwLock::new(Node {
                        game,
                        value: 0.0,
                        visits: 0,
                        terminal_status: TerminalStatus::Ongoing,
                        children: None,
                    }));
                    found_node = false
                }
            },
        };

        //Add dirichlet noise
        self.root_node.write().unwrap().add_policy_noise();
        found_node
    }
    pub fn root(&self) -> Arc<RwLock<Node<ChessGame<B>>>> {
        self.root_node.clone()
    }
    pub fn new(g: ChessGame<B>) -> Self {
        Self {
            root_node: Arc::new(RwLock::new(Node {
                children: None,
                game: g,
                value: 0.0,
                visits: 0,
                terminal_status: TerminalStatus::Ongoing,
            })),
        }
    }

    pub async fn run_rounds(
        &mut self,
        rounds: usize,
        eval_agent_api: Arc<tokio::sync::Mutex<EvalAgentAPI<B>>>,
        temp: f32,
    ) -> Option<SampleInf<B>> {
        for _ in 0..rounds {
            self.round(eval_agent_api.clone()).await;
        }
        self.sample_follow(temp)
    }

    ///Samples from the next nodes based on visit count and temperature.
    pub fn sample_follow(&self, temp: f32) -> Option<SampleInf<B>> {
        let root = self.root_node.read().unwrap();
        let root_visits = root.visits as f32;

        let mut move_distr: Vec<_> = root
            .children
            .as_ref()?
            .iter()
            .map(|c| c.read().unwrap().visit_count as f32 / root_visits)
            .collect();
        temperature(&mut move_distr, temp, 0.00001);

        let m = sample_index(&move_distr)?;

        let best_node: Arc<RwLock<Connection<ChessGame<B>>>> = root.children.as_ref()?[m].clone();
        let best_node = best_node.read().unwrap();
        Some(SampleInf {
            game: best_node.node.read().unwrap().game.clone(),
            w: best_node.value_sum as f64 / best_node.visit_count as f64,
        })
    }

    pub fn select(
        &mut self,
    ) -> Vec<(
        Arc<RwLock<Node<ChessGame<B>>>>,
        Arc<RwLock<Connection<ChessGame<B>>>>,
    )> {
        let mut current_node = self.root_node.clone();
        let mut path = vec![];
        while let Some(c) = &current_node.clone().read().unwrap().children {
            let parent_visits = current_node.read().unwrap().visits + 1;
            let (c, _ucb) = c
                .iter()
                .map(|c| (c, c.read().unwrap().ucb(parent_visits, path.is_empty())))
                .max_by(|a, b| a.1.cmp(&b.1))
                .unwrap();
            path.push((current_node.clone(), c.clone()));
            current_node = c.read().unwrap().node.clone();
        }
        return path;
    }
    async fn expand_node(
        game: Arc<RwLock<Node<ChessGame<B>>>>,
        eval_agent_api: Arc<tokio::sync::Mutex<EvalAgentAPI<B>>>,
    ) -> f32 {
        let (notify, handle) = {
            let game = game.read().unwrap();
            if game.terminal_status != TerminalStatus::Ongoing {
                return game
                    .get_trivial_eval()
                    .expect("Expected game to have trivial eval");
            }
            game.make_expand_request()
        };

        //We have to do the api access outside of the functions where game is borrowed to keep it send :>
        {
            //Free the lock as quickly as possible
            let mut eval_agent = eval_agent_api.lock().await;
            eval_agent
                .schedule_evaluations
                .push((handle.clone(), notify.clone()));
        }

        notify.notified().await;

        let (value, policy) = match handle.lock().await.get_output() {
            Some((v, p)) => (v, p),
            _ => panic!("Expected output variant"),
        };
        assert!((0.999..1.001).contains(&policy.iter().sum::<f32>()));
        game.write().unwrap().expand(value, policy)
    }
    pub async fn round(&mut self, eval_agent_api: Arc<tokio::sync::Mutex<EvalAgentAPI<B>>>) {
        let s = self.select();

        //Expand
        let mut value = {
            match s.last() {
                Some((_game, connection)) => {
                    let game = connection.read().unwrap().node.clone();
                    Self::expand_node(game, eval_agent_api).await
                }
                None => {
                    let v = Self::expand_node(self.root_node.clone(), eval_agent_api).await;
                    self.root_node.write().unwrap().add_policy_temperature(1.5);
                    v
                }
            }
        };

        //Backprop
        //value = value * -1.0;

        for (n, c) in s.into_iter().rev() {
            value = value * -1.0;

            let mut n = n.write().unwrap();
            let mut c = c.write().unwrap();

            n.visits += 1;
            c.update_value(value);
        }
    }
}

pub struct Connection<G: Game> {
    pub node: Arc<RwLock<Node<G>>>,
    pub policy: f32,
    pub value_sum: f32,
    pub visit_count: usize,
}

unsafe impl<G: Game> Send for Connection<G> {}

impl<G: Game> Connection<G> {
    pub fn update_value(&mut self, vn: f32) {
        self.value_sum += vn;
        self.visit_count += 1;
    }
    pub fn avg_value(&self) -> f32 {
        if self.visit_count == 0 {
            0.0
        } else {
            self.value_sum / self.visit_count as f32
        }
    }
    pub fn ucb(&self, parent_visits: usize, is_root_child: bool) -> f32 {
        self.avg_value()
            + C_PUCT * self.policy * ((parent_visits as f32).sqrt() / (1 + self.visit_count) as f32)
    }
}

pub struct Node<G: Game> {
    pub game: G,
    pub value: f32,
    pub visits: usize,
    pub terminal_status: TerminalStatus,
    pub children: Option<Vec<Arc<RwLock<Connection<G>>>>>,
}

pub fn temperature(v: &mut Vec<f32>, t: f32, epsilon: f32) {
    if t < 0.0001 {
        //At this point we just use argmax
        let mut max_idx = 0;
        let mut max_v = 0.0;
        for (i, v) in v.iter_mut().enumerate() {
            if *v > max_v {
                max_v = *v;
                max_idx = i;
            }
            *v = 0.0;
        }
        v[max_idx] = 1.0;
        return;
    }
    //println!("Apply temperature");
    let t = 1.0 / t;
    let mut p_sum = 0.0;
    for p in v.iter_mut() {
        *p = p.max(epsilon).powf(t);
        p_sum += *p;
    }
    for p in v.iter_mut() {
        *p /= p_sum;
    }
}

///Samples a random index from a distribution where all values add up to one. May return none if the distribution sum is smaller than one
pub fn sample_index(distr: &[f32]) -> Option<usize> {
    let mut val = rand::rng().random_range(0.0..1.0);
    if val == 0.0 {
        val = 1.0;
    }
    let mut accum = 0.0;

    for (idx, item) in distr.iter().enumerate() {
        accum += *item;
        if accum >= val {
            return Some(idx);
        }
    }
    None
}

impl<B: Backend> Node<ChessGame<B>> {
    pub fn add_policy_noise(&mut self) {
        if let Some(c) = &self.children {
            let dirchlet = dirichlet(DIRICHLET_ALPHA, c.len());
            for (connection, noise) in c.iter().zip(dirchlet) {
                let policy = &mut connection.write().unwrap().policy;
                *policy = (1.0 - NOISE_MIXING) * *policy + NOISE_MIXING * noise;
            }
        }
    }

    pub fn add_policy_temperature(&mut self, t: f32) {
        if let Some(c) = &self.children {
            let mut new_policy_vector = c.iter().map(|c| c.read().unwrap().policy).collect();
            temperature(&mut new_policy_vector, t, 0.001);
            for (connection, policy) in c.iter().zip(new_policy_vector) {
                connection.write().unwrap().policy = policy;
            }
        }
    }

    pub fn make_expand_request(&self) -> (Arc<Notify>, Arc<tokio::sync::Mutex<EvalHandle<B>>>) {
        let notify = Arc::new(Notify::new());

        let mut position_tensors = Vec::with_capacity(TEMPORAL_BOARDS);
        let fifty_counter = self.game.fifty_move_counter as f32 / 50.0;
        let rep_counter = (self
            .game
            .three_fold_counter
            .get(&self.game.board.get_hash())
            .unwrap_or(&1)
            - 1) as f32
            / 50.0;
        for tb in self.game.temporal_buffer {
            let position_tensor =
                Tensor::<B, 3>::from(state_to_tensor(&tb, rep_counter, fifty_counter));
            position_tensors.push(position_tensor);
        }
        let position_tensor = Tensor::<B, 3>::from(state_to_tensor(
            &self.game.board,
            rep_counter,
            fifty_counter,
        ));
        position_tensors.push(position_tensor);

        let position_tensor = Tensor::<B, 3>::cat(position_tensors, 0);

        let policy_mask = Tensor::<B, 1, Bool>::from(
            chess_handler::policy_mask_creator::create_policy_mask(&self.game.board),
        );

        let eval_handle: Arc<tokio::sync::Mutex<EvalHandle<B>>> = Arc::new(
            tokio::sync::Mutex::new(EvalHandle::Scheduled(position_tensor, policy_mask)),
        );

        (notify, eval_handle)
    }

    pub fn get_trivial_eval(&self) -> Option<f32> {
        match self.terminal_status {
            TerminalStatus::Lost => Some(-1.0),
            TerminalStatus::Won => Some(1.0),
            TerminalStatus::Draw => Some(0.0),
            _ => None,
        }
    }

    pub fn expand(&mut self, value: f32, policy: Vec<f32>) -> f32 {
        if self.terminal_status != TerminalStatus::Ongoing {
            eprintln!("WARNING: Node has terminal status and expand was called anyways");
            return self.get_trivial_eval().unwrap();
        }

        let (value, children) = self.game.expand_value_policy(value, policy);
        assert!((0.999..1.001).contains(&children.iter().map(|(p, _)| p).sum::<f32>()));
        self.children = Some(
            children
                .into_iter()
                .map(|(policy, child)| {
                    let terminal_status = child.is_terminal();
                    Arc::new(RwLock::new(Connection {
                        node: Arc::new(RwLock::new(Node {
                            game: child,
                            value: 0.0,
                            visits: 0,
                            children: None,
                            terminal_status,
                        })),
                        policy,
                        value_sum: 0.0,
                        visit_count: 0,
                    }))
                })
                .collect(),
        );
        self.value = value;

        value
    }
}
