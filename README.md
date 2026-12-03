# catan-gnn
Are you a Settlers of Catan fan? Use this model to figure out the starting settlement positions with the highest win probability. 

Included in this repo is the file used to generate 10,000 simulated catan boards. 3 player types, RandomPlayer, WeightedPlayer, and AlphaBetaPlayer are used. Each player type plays on the 10,000 boards separatley, creating 30,000 total simulated games. I merge the validation sets for all three player types for initial parameter tuning, and then tune again on the player type that performs the best on the model. 

A graph-neural-network with a sigmoid activation layer is used. 
