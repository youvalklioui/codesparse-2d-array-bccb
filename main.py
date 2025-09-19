import argparse
import json


from dictionaries.dictionary_generator import generate_2d_array, generate_dictionaries
from utils.utils import set_random_seeds
from utils.evaluate import run_experiment

SEED=1234


def main():
    
    
    parser = argparse.ArgumentParser(description="Main script to manage the generation of the 2D sparse array, the dictionaries, and to run the experiments.")
    parser.add_argument('--config', type=str, help='Path to JSON config file.')
    subparsers = parser.add_subparsers(dest='command', help="Choose between 'create-2d-array', 'create-dictionaries', and 'run-experiment'.")

    parser_array = subparsers.add_parser("create-2d-array", help="Generates a 2D sparse array and saves its coordinates to a .pt file. Refer to the generate_2d_array function under dictionaries/dictionary_generator.py for more details.")
    parser_array.add_argument('--num_elements', type=int, default=20, help='Number of elements in the 2D sparse array.')
    parser_array.add_argument('--x_max_aperture', type=int, default=50, help='Max aperture in the x dimension.')
    parser_array.add_argument('--y_max_aperture', type=int, default=15, help='Max aperture in the y dimension.')

    parser_dictionaries_generate = subparsers.add_parser("create-dictionaries", help="Generates a set of dictionaries of different sizes to compare the runtimes. Refer to the generate_dictionaries function under dictionaries/dictionary_generator.py for more details.")
    parser_dictionaries_generate.add_argument('--array_path', type=str, help="Path to the 2d array file generated with 'create-2d-array'. The 2d array's coordinates will be used to generated each dictionary.")
    parser_dictionaries_generate.add_argument('--subdictionary_lengths_f1', type=int, nargs='+', default=[32, 64], help='List of dictionary lengths for estimating the harmonics in the first dimension f_{1,k}.')
    parser_dictionaries_generate.add_argument('--subdictionary_lengths_f2', type=int, nargs='+', default=[32], help='List of dictionary lengths for estimating the harmonics in the second dimension f_{2,k}.')



    parser_experiment = subparsers.add_parser("run-experiment", help="Records the runtime of the fast and regular implementation of ISTA, FISTA and ADMM for each value in niter. The relative reconstruction error between the two implementations is also recorded. The results are saved to a .pt file under ./outputs. Refer to the run_experiment function under utils/evaluate.py for more details.")
    parser_experiment.add_argument('--dictionaries_path', type=str, help='Path to the .py file generated using "create-dictionaries" command.')
    parser_experiment.add_argument('--snr', type=int, default=15, help='Value of the signal-to-noise ratio (SNR) in dB used for all the measurement vectors.')
    parser_experiment.add_argument('--niter', type=int, nargs='+', default=[50, 100], help='Number of iterations at which the runtime is sampled for all of the iterative methods.')

 
        



    args = parser.parse_args()
    set_random_seeds(SEED)

    # default config file path (can be overridden via --config)
    if not getattr(args, 'config', None):
        args.config = './config.json'

    # Load config and apply subcommand args from the config file.
    if args.config:
        with open(args.config, 'r') as f:
            config = json.load(f)
            # If no command was provided on the CLI, default to 'create-testset'
            if not args.command:
                print("Please provide a command: 'create-2d-array', 'create-dictionaries', or 'run-experiment'.")
            command_args = config.get(args.command, {})
            for key, value in command_args.items():
                setattr(args, key, value)

    if args.command == 'create-2d-array':
        generate_2d_array(args.num_elements, args.x_max_aperture, args.y_max_aperture)
    elif args.command == 'create-dictionaries':
        generate_dictionaries(args.array_path, args.subdictionary_lengths_f1, args.subdictionary_lengths_f2)
    elif args.command == 'run-experiment':
        run_experiment(args.dictionaries_path, args.niter, args.snr, args.ntrials)


if __name__ == '__main__':
    main() 

