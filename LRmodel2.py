#DATA PREPARING AND LOADING 
import torch
from torch import nn 
import matplotlib 
from matplotlib import pyplot as plt
import numpy as np 


#create device agnostic code 
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

weight = 0.7
bias = 0.3 
start = 0
end = 1 
step = 0.01

X_data = torch.arange(start, end, step).unsqueeze(dim=1)
Y_data = X_data * weight + bias 

training_size = int(len(X_data) * 0.8)

X_train, X_test = X_data[:training_size], X_data[training_size:]
Y_train, Y_test = Y_data[:training_size], Y_data[training_size:]

print(len(X_train), len(Y_train))
print(len(X_test), len(Y_test))





def plot_predictions(train_data=X_train,
                     train_labels=Y_train,
                     test_data=X_test,
                     test_labels=Y_test,
                     predictions=None):
    
    """
    plots training data, test data and compares predictions
    """
    plt.figure(figsize=(10, 7))

    #Plot training data in blue 
    plt.scatter(train_data, train_labels, c="b", s=4, label="Training data")

    #Plot test data in green 
    plt.scatter(test_data, test_labels, c="g", s=4, label="Testing data")

    if predictions is not None:
        #Plot the predictions if exist 
        plt.scatter(test_data, predictions, c="r", s=4, label="Predictions vs Test")
    plt.legend(prop={"size": 14})
    plt.show()

plot_predictions(X_train, Y_train, X_test, Y_test)
# BUILDING MODEL  

class LinearRegressionModelV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_layer = nn.Linear(in_features=1,
                                      out_features=1)
    def forward(self, x:torch.Tensor) -> torch.Tensor: 
        return self.linear_layer(x)
torch.manual_seed(42)
model1 = LinearRegressionModelV2()
print(model1, model1.state_dict())
#TRAINNG MODEL 
#switching model to cuda/gpu
print(next(model1.parameters()).device)
model1.to(device)
print(next(model1.parameters()).device)

#training loop now and loss + optimzier
lossfn = nn.L1Loss()
optimizer = torch.optim.SGD(model1.parameters(), lr=0.01)
#think: what do you need to optimizer and how much do you need 
#to optimize this by 

X_train = X_train.to(device)
X_test = X_test.to(device)
Y_test = Y_test.to(device)
Y_train = Y_train.to(device)

epochs = 100 
epoch_list =[]
test_loss = []
training_loss = []

for epoch in range(epochs):
    model1.train()
    y_pred = model1(X_train)
    loss = lossfn(y_pred, Y_train)
    optimizer.zero_grad() 
    loss.backward() 
    optimizer.step() 
    print(model1.state_dict())

    #testing 
    model1.eval() 
    with torch.inference_mode():
        test_preds = model1(X_test)
        test_loss_value= lossfn(test_preds, Y_test)

    epoch_list.append(epoch)
    test_loss.append(test_loss_value)
    training_loss.append(loss)
    if epoch % 10 == 0: 
        print(epoch_list[epoch], training_loss[epoch], test_loss[epoch])

#visualizing the predictions 

plot_predictions(predictions=test_preds)

#SAVING AND LOADING 

#we first have to import path as we want to create a path to our model 
from pathlib import Path

MODEL_PATH = Path(model1)
MODEL_PATH.mkdir(parents=True, exist_ok=True)

#create model save path 
MODEL_NAME = ".pth"
MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME


torch.save(obj=model1.parameters(), f=MODEL_SAVE_PATH)

