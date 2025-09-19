import os
import torch

from dictionaries.dictionary_generator import single_measurement_vector
from iteratives import iterative
from utils.utils import randi, dictionary_mapping

BASE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUTPUTS_PATH = f"{BASE_PATH}/outputs"



def run_experiment(dictionaries_path, niters, snr, ntrials):
    experiment = {}
    experiment['data'] = {}
    dictionaries = torch.load(dictionaries_path, weights_only = True)
    array_coordinates = dictionaries['metadata']['array_coordinates']
    L1s = dictionaries['metadata']['subdictionary_lengths_f1']
    L2s = dictionaries['metadata']['subdictionary_lengths_f2']
    x_max_aperture = dictionaries['metadata']['x_max_aperture']
    y_max_aperture = dictionaries['metadata']['y_max_aperture']
    min_separation = 1/torch.sqrt(torch.tensor(x_max_aperture**2 + y_max_aperture**2))
    experiment['metadata'] = {
        'dictionaries_path': dictionaries_path,
        'niters': niters,
        'snr': snr,
        'ntrials': ntrials
    }

    for method in ['ISTA','FISTA','ADMM']:
        experiment['data'][method] = {}
        for L1 in L1s:
            experiment['data'][method][L1] = {}
            for L2 in L2s:
                experiment['data'][method][L1][L2] = {}
                harmonic_grid_f1 = torch.arange(-1 / 2, 1 / 2, 1 / L1, dtype =torch.float64)
                harmonic_grid_f2 = torch.arange(-1 / 2, 1 / 2, 1 / L2, dtype =torch.float64)
                D = dictionaries['data'][L1][L2]
                Q = dictionary_mapping(D, L1, L2, method)
                
                reconstruction = {}
                reconstruction['regular'] = torch.zeros( (L1, L2), dtype=torch.complex128)
                reconstruction['fast'] = torch.zeros( (L1, L2), dtype=torch.complex128)

                time_elapsed = {}
                time_elapsed['regular'] = torch.zeros(ntrials, dtype = torch.float64)
                time_elapsed['fast'] = torch.zeros(ntrials, dtype = torch.float64)
                error = torch.zeros(ntrials)
                    
                for niter in niters:
                    experiment['data'][method][L1][L2][niter] = {}
                    for s in range(ntrials):
                        print(f"Evaluating {method} in both regular and fast mode with L1={L1}, L2={L2}, niter={niter}, snr={snr}, trial {s+1}/{ntrials}...", end='\r', flush=True)
                        max_number_sources = randi(1,10,1).item()
                        y = single_measurement_vector(array_coordinates, snr, max_number_sources, min_separation, harmonic_grid_f1, harmonic_grid_f2)
                        for mode in ['regular','fast']: 
                                reconstruction[mode], time_elapsed[mode][s] = iterative(method, mode, y, D, Q, L1, L2, niter)
                        error[s] = torch.norm(reconstruction['regular'] - reconstruction['fast'])/torch.max(torch.norm(reconstruction['regular']), torch.tensor(1e-10))

                    experiment['data'][method][L1][L2][niter]['error'] = torch.mean(error).item()
                    experiment['data'][method][L1][L2][niter]['time'] = {mode: torch.mean(time_elapsed[mode]).item() for mode in ['regular', 'fast']}

        iters_tag = "_".join(map(str, niters))
        experiment_tag = f"experiment_{snr}dbsnr_{ntrials}trials_{iters_tag}_iters"

        outputs_path = f"{OUTPUTS_PATH}/{experiment_tag}"
        os.makedirs(outputs_path, exist_ok=True)
        torch.save(experiment, f"{outputs_path}/{experiment_tag}.pt")  

        print(f"Checkpoint results for {method} saved under {outputs_path} as {experiment_tag}.pt")
