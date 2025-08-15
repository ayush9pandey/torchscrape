import os
from bioscrape.types import Model
from bioscrape.simulator import py_simulate_model
import numpy as np
import pylab as plt
import pandas as pd
import multiprocessing
import logging
import time

# Create directories if they don't exist
if not os.path.exists('data'):
    os.makedirs('data')
if not os.path.exists('logs'):
    os.makedirs('logs')
if not os.path.exists('results'):
    os.makedirs('results')

# Set up logging
logging.basicConfig(filename='logs/inference.log', level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')
logging.info("Instance run at {}".format(time.asctime()))

species = ['I', 'X', 'Y']
reactions = [(['X'], [], 'massaction', {'k':'d1'}), 
             ([], ['X'], 'hillpositive', {'s1':'I', 'k':'k1', 'K':'KR', 'n':2}),
             (['X'],['Y'],'massaction', {'k':'k2'})]
k1 = 50.0
d1 = 0.5
k2 = 10
params = [('k1', k1), ('d1', d1), ('KR', 20), ('k2',k2)]
initial_condition = {'X':0, 'I':0}
M = Model(species = species, reactions = reactions, parameters = params, 
          initial_condition_dict = initial_condition)

num_trajectories = 4 # each with different initial condition
initial_condition_list = [{'I':5},{'I':10},{'I':15},{'I':20}] 
timepoints = np.linspace(0,5,100)
result_list = []
for init_cond in initial_condition_list:
    M.set_species(init_cond)
    result = py_simulate_model(timepoints, Model = M)
    result_list.append(result)
exp_data = pd.DataFrame()
exp_data['timepoints'] = timepoints
for i in range(num_trajectories):
    exp_data['X' + str(i)] = result_list[i]['X'] + np.random.normal(5, 1, size = np.shape(result['X']))
    exp_data['Y' + str(i)] = result_list[i]['Y'] + np.random.normal(5, 1, size = np.shape(result['Y']))
    plt.plot(timepoints, exp_data['X' + str(i)], 'r', alpha = 0.3)
    plt.plot(timepoints, exp_data['Y' + str(i)], 'r', alpha = 0.3)
    plt.plot(timepoints, result_list[i]['X'], 'k', linewidth = 3)
    plt.plot(timepoints, result_list[i]['Y'], 'k', linewidth = 3)
plt.xlabel('Time')
plt.ylabel('Species (Data and Simulation)')
plt.savefig("results/multiple_measurements_data_and_initial_sim.png")
plt.close()

exp_data.to_csv('data/multiple_measurements.csv')
exp_data = []
for i in range(num_trajectories):
    df = pd.read_csv('data/multiple_measurements.csv', usecols = ['timepoints', 'X'+str(i),'Y'+str(i)])
    df.columns = ['timepoints', 'X', 'Y']
    exp_data.append(df)

from bioscrape.inference import py_inference
prior = {'d1' : ['uniform', 0.1, 10], 'k1' : ['uniform',0,100], 'KR' : ['uniform',0,100], 'k2':['uniform', 0, 100]}
nwalkers = 200
nsteps = 4000
start = time.time()
sampler, pid = py_inference(Model = M, exp_data = exp_data, measurements = ['X','Y'], time_column = ['timepoints'],
                            initial_conditions = initial_condition_list,
                            nwalkers = nwalkers, init_seed = 0.15, nsteps = nsteps, sim_type = 'deterministic',
                            params_to_estimate = ['d1','k1','KR', 'k2'], prior = prior,
                            convergence_check = False, parallel=True)
end = time.time()

runtime = end - start
print("Time taken for parallel inference: ", runtime)
logging.info("Time taken for parallel inference: {}".format(runtime))

# Efficiency metrics
try:
    autocorr_time = sampler.get_autocorr_time()
    total_samples = nwalkers * nsteps
    effective_sample_size = total_samples / autocorr_time
    efficiency = effective_sample_size / runtime

    logging.info("Autocorrelation time for each parameter: \n" + str(autocorr_time))
    logging.info("Effective sample size for each parameter: \n" + str(effective_sample_size))
    logging.info("Efficiency (ESS/second): \n" + str(efficiency))
except Exception as e:
    logging.error("Could not calculate efficiency metrics: {}".format(e))


param_report, figs = pid.plot_mcmc_results(sampler, convergence_check = True)
figs[2].savefig("results/multiple_measurements_corner.png")
logging.info("Parameter report: \n" + str(param_report))
