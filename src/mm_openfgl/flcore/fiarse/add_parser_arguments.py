from argparse import ArgumentParser

def new_arguements(parser: ArgumentParser):
    parser.add_argument('--lr', type=float, default=0.05, help='learning rate')
    parser.add_argument('--lr-mask', type=float, default=0.1, help='learning rate for mask')
    parser.add_argument('--lr-global', type=float, default=1.0, help='global learning rate or mixing factor baseline')
    parser.add_argument('--lr-global-mode', type=str, default='auto', choices=['auto', 'fixed'], help='strategy for combining client updates (auto uses full averaging when possible)')
    parser.add_argument('--lr-diminish', action='store_true', help='diminish the learning rate')
    parser.add_argument('--lr-decay', type=int, default=10, help='number of communication rounds diminish the learning rate')
    parser.add_argument('--lr-global-warmup-rounds', type=int, default=0, help='warmup rounds for global mixing factor')
    parser.add_argument('--lr-global-decay-step', type=int, default=0, help='step interval to decay the global mixing factor')
    parser.add_argument('--lr-global-decay-gamma', type=float, default=1.0, help='decay multiplier applied every decay step')
    parser.add_argument('--lr-global-min', type=float, default=0.0, help='minimum value for the global mixing factor')
    parser.add_argument('--T', type=int, default=100, help='Communication rounds')

    # Setting for local iterations 
    parser.add_argument('--K', type=int, default=5, help='Local iterations/epochs')
    parser.add_argument('--K-unit', type=str, default='iterations', help='iterations, epochs, total_size')

    # Setting for the pruning model 
    parser.add_argument('--model-size', action='extend', nargs='+', help='The size of the model')
    parser.add_argument('--model-dist', action='extend', nargs='+', help='How the model size is different')
    
    # Save checkpoints 
    parser.add_argument('--save-ckpt-only', action='store_true', help='store the checkpoint')
    parser.add_argument('--save-freq', type=int, default=20, help='save check point every k rounds')