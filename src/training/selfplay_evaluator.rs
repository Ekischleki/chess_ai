use std::{mem, sync::Arc, thread, time::Duration};

use burn::{prelude::Backend, tensor::{Bool, Tensor}};
use tokio::sync::{Mutex, Notify};

use crate::model::model::Model;

pub struct EvaluationAgent<B: Backend> {
    pub api: Arc<tokio::sync::Mutex<EvalAgentAPI<B>>>,
    pub model: Model<B>
}

impl<B: Backend> EvaluationAgent<B> {
    pub fn new(model: Model<B>) -> (Self, Arc<Mutex<EvalAgentAPI<B>>>) {
        let api = Arc::new(Mutex::new(EvalAgentAPI {v: vec![]}));
        (Self {
            model,
            api: api.clone()
        }, api)
    }
    pub async fn run(self) {
        loop {

            tokio::time::sleep(Duration::from_millis(20)).await; //Allow for greater pooling

            let mut api = self.api.lock().await;
            //Lets hope this doesnt create any deadlocks. You shouldnt have your scheduled handle locked while not having the api locked
            let (handles, inputs): (Vec<_>, Vec<_>) = api.v.drain(..).filter_map(|f| Some((f.clone(), f.0.blocking_lock().get_scheduled()?))).unzip();
            
            drop(api);

            let (boards, policy_masks): (Vec<_>, Vec<_>) = inputs.into_iter().unzip();
            let boards: Tensor::<B, 4>  = Tensor::stack(boards, 0);
            let policy_masks: Tensor::<B, 2, Bool> = Tensor::stack(policy_masks, 0);

            let (value, policy) = self.model.forward(boards, policy_masks);
            let policy_length = policy.dims()[1];

            let values = value.to_data().to_vec::<f32>().expect("Expected values").into_iter();
            let policies = policy.to_data().to_vec::<f32>().unwrap();
            let policies = policies.chunks_exact(policy_length);

            for ((v, p), (h, n)) in values.zip(policies).zip(handles) {
                let mut h = h.blocking_lock();
                *h = EvalHandle::Output(v, p.to_vec());
                drop(h); //we dont wanna be holding the lock to h anymore once our thread
                n.notify_waiters();
            }
        }
    }
}

pub struct EvalAgentAPI<B: Backend> {
    pub v: Vec<(Arc<tokio::sync::Mutex<EvalHandle<B>>>, Arc<Notify>)>
}

pub enum EvalHandle<B: Backend> {
    Scheduled(Tensor<B, 3>, Tensor<B, 1, Bool>),
    Processing,
    Output(f32, Vec<f32>),
    Empty
}

impl<B: Backend> EvalHandle<B> {
    pub fn get_scheduled(&mut self) -> Option<(Tensor<B, 3>, Tensor<B, 1, Bool>)> {
        if let Self::Scheduled(_, _) = &self {
            let m = mem::replace(self, Self::Processing);
            match m {
                Self::Scheduled(a, b) => Some((a, b)),
                _ => {
                    println!("Expected self to be EvalHandle::Scheduled, but it wasn't");
                    *self = m;
                    None
                }
            }
        } else {
            None
        }
    }
    pub fn get_output(&mut self) -> Option<(f32, Vec<f32>)> {
        if let Self::Output(_, _) = &self {
            let m = mem::replace(self, Self::Processing);
            match m {
                Self::Output(a, b) => Some((a, b)),
                _ => {
                    println!("Expected self to be EvalHandle::Output, but it wasn't");
                    *self = m;
                    None
                }
            }
        } else {
            None
        }
    }
}