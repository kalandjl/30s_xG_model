# 30s_xG_model

For this project, the goal is the create an xG model which predicts, at any given time, the xG (Expected Goals) that a football team will generate in the next 30 seconds. The 2022 world cup will be the primary source of data in training the desired model. 

# Dataset

The first important dataset that will be used is PFF FC's 2022 World Cup dataset, which contains tracking data for each player, including the referee, for the duration of each game in the tournament. While this data is reliable, I plan for this model to be ran on live games. In order to obtain positonal data from live games, SoccerNet's GSR (Game State Reconstruction) pipeline will be used. GSR gives much more noisy and choppy data, so I will make the PPF FC's data look more similar to GSR's. In doing so I hope to produce a more robust and applicable model, even if the final accuracy isn't as high.  

Statbomb's open shot data, avaliable on github will also be instrumental. This dataset will give us the shot data of each World Cup game, including the time of shot and the xG of said shot. With this, we can obtain the true xG generated in 30 seconds after any given time, given us the data to improve our model on.

# Model

The model I plan to use is, ironically, an XGBoost model. Because the actualy 30 second xG generation through a match is mostly zeros with rare spikes, linear regression or other, more simple architectures will likley not fit well with the objective. Tree models like XGBoost excel at finding combinations and nonlinear effect. A Poisson objective will be used as it is built for non-neggative targets with lots of zeros, so predictions are never negative. Expected goals is exactly the quantity Poisson is designed for. 

# Training
The player position dataset tracks positions 30 times per second - much more than the model will need. Instead the training dataset will comprise of five frames per second of match play, which is roughly 64 games  x 90 minutes x 60 seconds x 4 frames = 1.8 million frames (roughly, not counting extra time or other externalities). We will use 5-fold cross-validation grouped by match. Every match takes a turn as validation data. We will quarantine 10 matches as the test set, then split the remaining 54 matches into 5 groups of about 11 matches each. We will perform 5 training rounds, each with one of the 5 groups getting a turn as the validation set, the rest as the training set. Then we will train the final model on all 54 matches with settings I'll decide on as the training process gives insights. The final model will be scored on the quarantines, held-out 10 match data once, giving a final, honest estimate of how the model performs on unseen games.

# Demo

I plan to make a website to display my development process and ideation, as well as nice live demos on copyright free soccer matches. 