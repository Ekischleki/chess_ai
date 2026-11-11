pub trait Game {
    type Model;
    fn print_game(&self);
    ///Returns all possible moves from this position and runs the model on the current move returning the value head and the model evaluation for each child move. Value should be normalized between -1 and 1 and policy should have softmax applied
    fn expand_node(&self, model: &Self::Model) -> (f32, Vec<(f32, Self)>) where Self: Sized;

    //Return whether this node is terminal
    fn is_terminal(&self) -> TerminalStatus;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TerminalStatus {
    Won,
    Lost,
    Draw,
    Ongoing
}


