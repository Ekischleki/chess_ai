use burn::optim::SquareAvgState;
use chess::{Board, ChessMove, Rank, Square};

pub fn policy_index_to_move(mut policy_index: usize, board: &Board) -> Option<chess::ChessMove> {
    if policy_index >=  64 * 64 - 1 {
        policy_index -= 64 * 64 - 1; // Adjust for promotions
        let piece_offset = policy_index % 4;
        policy_index /= 4;
        let src_file = (policy_index % 8) as u8;
        policy_index /= 8;
        let dest_file = (policy_index % 8) as u8;
        todo!()
    }
    let src_file = policy_index % 8;
    policy_index /= 8;
    let src_rank = policy_index % 8;
    policy_index /= 8;
    let dest_file = policy_index % 8;
    policy_index /= 8;
    let dest_rank = policy_index % 8;

    let m = ChessMove::new(Square::make_square(Rank::from_index(src_rank), chess::File::from_index(src_file)),
    Square::make_square(Rank::from_index(dest_rank), chess::File::from_index(dest_file)), None);
    Some(m)
}