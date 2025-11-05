import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

class MultiLayerPerceptron(nn.Module):
    def __init__(self, input_size):
        super(MultiLayerPerceptron, self).__init__()
        self.input_features = input_size
        self.fc1 = nn.Linear(input_size, 12)
        self.fc2 = nn.Linear(12, 4)
        self.fc3 = nn.Linear(4, 1)

    def forward(self, X):
        X = self.fc1(X)
        X = torch.sigmoid(X)
        X = self.fc2(X)
        X = torch.sigmoid(X)
        return self.fc3(X)
    

data = load_breast_cancer()
X = data.data
y = data.target.reshape(-1, 1)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.33, random_state=42)

# standardise the input data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)

X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

n_features = 30
    
model = MultiLayerPerceptron(input_size=n_features)
criterion = nn.BCEWithLogitsLoss()
optimiser = optim.SGD(model.parameters(), lr=0.001)

epochs = 1000
for epoch in range(epochs):
    model.train() # set to training mode
    y_pred = model(X_train_tensor) # make predictions with inintal parameter values

    loss = criterion(y_pred, y_train_tensor) # calculate the loss
    loss.backward() # propagate the loss backwards
    optimiser.step() # update the parameters

    if((epoch + 1) % 100 == 0):
        print(f'Epoch: {(epoch+1) / epochs}, Loss: {loss.item():.4f}')

model.eval() # set to evaluation mode
with torch.no_grad(): # disable gradient calculation
    z = model(X_test_tensor) # get the z-values (z = w1x1 + w2x2 + ... wnxn + b)
    probabilities = torch.sigmoid(z) # squash down to (0-1) range
    predictions = probabilities.round()


print('-'*55)
print('Classification Report on Test Dataset')
print('-'*55)
print(classification_report(y_test, predictions)) # classification report to analyse model predictions
print('-'*55)