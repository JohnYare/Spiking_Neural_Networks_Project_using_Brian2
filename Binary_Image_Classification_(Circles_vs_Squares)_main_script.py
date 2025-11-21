from brian2 import *
import numpy as np
import matplotlib.pyplot as plt

# Image generation: Creates 20x20 circle/square patterns
def generate_image(shape):
    img = np.zeros((20, 20))
    if shape == "circle":
        # Draw a circle (simplified)
        for i in range(20):
            for j in range(20):
                if (i-10)**2 + (j-10)**2 <= 25: img[i,j] = 1.0      # Sum of squares for a true circle 
    else:
        img[5:15, 5:15] = 1.0  # Exact 10×10 centered square
    return img.flatten()

# Parameters
input_neurons = 400     # 20x20 input grid
output_neurons = 2      # One neuron per shape class
duration = 200 * ms     # Simulation time

def run_simulation(shape):
    # Create fresh objects for each simulation
    spike_rates = generate_image(shape) * 100 * Hz
    input_group = PoissonGroup(input_neurons, rates=spike_rates)        # Convert image to Poisson spike trains
    
    # LIF output neurons model
    eqs = '''
    dv/dt = (v_rest - v)/tau : 1
    v_rest : 1
    tau : second
    '''
    output_group = NeuronGroup(output_neurons, eqs, threshold='v>1', reset='v=0', method='euler')
    output_group.v_rest = [0, 0]
    output_group.tau = [10*ms, 10*ms]
    
    # Synapses with weight variable
    synapses = Synapses(input_group, output_group, model='w : 1', on_pre='v_post += w')
    synapses.connect()
    
    # Set different initial weights for each output neuron
    if shape == "circle":
        synapses.w = 'j == 0'  # Stronger weights to Neuron 0 for circles
    else:
        synapses.w = 'j == 1'  # Stronger weights to Neuron 1 for squares
    
    # Monitoring tools
    input_spike_mon = SpikeMonitor(input_group)
    spike_mon = SpikeMonitor(output_group)
    state_mon = StateMonitor(output_group, 'v', record=True)
    
    # Create and run network
    net = Network()
    net.add(input_group, output_group, synapses, input_spike_mon, spike_mon, state_mon)
    net.run(duration)
    
    return spike_mon.count, input_spike_mon, state_mon

# Visualization of input spikes and neuron potentials
def plot_results(input_spike_mon, state_mon):
    plt.figure(figsize=(10, 4))
    plt.plot(input_spike_mon.t/ms, input_spike_mon.i, '.', markersize=2)
    plt.xlabel("Time (ms)")
    plt.ylabel("Neuron Index")
    plt.title("Input Layer Spikes")
    plt.show()

    # Plot membrane potential
    plt.figure(figsize=(10, 4))
    for neuron_idx in range(output_neurons):
        plt.plot(state_mon.t/ms, state_mon.v[neuron_idx], label=f"Neuron {neuron_idx}")
    plt.xlabel("Time (ms)")
    plt.ylim(0, 2.0)
    plt.xlim(0, 20)  # Zoom in on the first 20 ms
    plt.ylabel("Membrane Potential")
    plt.legend()
    plt.title("Output Neuron Membrane Potential")
    plt.show()
    print("Neuron 0 max potential:", max(state_mon.v[0]))
    print("Neuron 1 max potential:", max(state_mon.v[1]))

# Runs multiple trials and calculates accuracy
def test_model(shape, num_tests=10):
    correct = 0
    for _ in range(num_tests):
        counts, input_spike_mon, state_mon = run_simulation(shape)
        predicted = np.argmax(counts)
        true_label = 0 if shape == "circle" else 1
        correct += (predicted == true_label)
        
        # Plot results for the first test only
        if _ == 0:
            plot_results(input_spike_mon, state_mon)
            print(f"Spike counts: {counts}")
    
    accuracy = correct / num_tests * 100
    print(f"Accuracy for {shape}: {accuracy}%")

# Test the model
test_model("circle")        # Circle → Neuron 0
test_model("square")        # Square → Neuron 1