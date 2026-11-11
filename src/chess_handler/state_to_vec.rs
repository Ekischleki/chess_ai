use chess::{Board, File, Piece, Rank, Square};

// 12 for 6 different piece types * 2 colors, 4 for castling rights, 1 for en passant, 1 for how often the position has repeated, 1 for 50 move rule
pub fn state_to_tensor(board: &Board, repeated: f32, fifty_move_rule: f32) -> [[[f32; 8]; 8]; 19] {
    let mut tensor = [[[0.0; 8]; 8]; 19];
    let own_color = board.side_to_move();
    let own_castle_rights = board.castle_rights(own_color);
    let opponent_castle_rights = board.castle_rights(!own_color);

    let own_castle_kingside = if own_castle_rights.has_kingside() {1.0} else {0.0};
    let own_castle_queenside = if own_castle_rights.has_queenside() {1.0} else {0.0};
    let opponent_castle_kingside = if opponent_castle_rights.has_kingside() {1.0} else {0.0};
    let opponent_castle_queenside = if opponent_castle_rights.has_queenside() {1.0} else {0.0};
    let is_black = own_color == chess::Color::Black;

    for file in 0..8 {
        for rank in 0..8 {
            let sq = Square::make_square(Rank::from_index(rank), File::from_index(file));
            let piece_inf = board.piece_on(sq).and_then(|f| Some((f, board.color_on(sq)?)));
            
            if let Some((piece, piece_color)) = piece_inf {
                let is_own_piece = own_color == piece_color;
                let offset = if is_own_piece { 0 } else { 6 }; // 6 for the opponent's pieces
                //We flip the board for if we are black to have a consistent representation (Actually lets not do that, since wed also have to flip the policy vector)
                let piece_rank = //if is_black { rank } else { 7 - rank }; 
                rank;
                let piece_file = //if is_black { file } else { 7 - file }; 
                file;
                let piece_type_index = match piece {
                    Piece::Pawn => 0,
                    Piece::Knight => 1,
                    Piece::Bishop => 2,
                    Piece::Rook => 3,
                    Piece::Queen => 4,
                    Piece::King => 5,
                } + offset;
                tensor[piece_type_index][piece_rank][piece_file] = 1.0;

                
            }
            tensor[12][rank][file] = own_castle_kingside; 
            tensor[13][rank][file] = own_castle_queenside; 
            tensor[14][rank][file] = opponent_castle_kingside; 
            tensor[15][rank][file] = opponent_castle_queenside; 

            tensor[17][rank][file] = repeated; 
            tensor[18][rank][file] = fifty_move_rule; 

        }
    };

    if let Some(ep_square) = board.en_passant() {
        let rank = ep_square.get_rank() as usize;
        let file = ep_square.get_file() as usize;
        let piece_rank = //if is_black { rank } else { 7 - rank }; 
        rank;
        let piece_file = //if is_black { file } else { 7 - file }; 
        file;
        tensor[16][piece_rank][piece_file] = 1.0;
    }

    tensor
}