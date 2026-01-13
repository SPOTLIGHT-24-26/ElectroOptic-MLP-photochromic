import torch
import torch.nn as nn

import numpy as np
import matplotlib.pyplot as plt

# Neural network model
class XORModel(nn.Module):
    def __init__(self, input_dim=3, device='cpu'):
        super(XORModel, self).__init__()
        self.fc1 = nn.Linear(input_dim, input_dim, bias=False, device=device)
        self.fc2 = nn.Linear(input_dim, 1, bias=False, device=device)
        self.tanh = nn.Tanh()
    
    def forward(self, x):
        x = self.tanh(self.fc1(x))
        x = self.tanh(self.fc2(x))
        return x

# Training and validation function
def train_model(model, criterion, optimizer, train_loader, val_loader, epochs=100, device='cpu'):
    training_loss = []
    validation_loss = []
    best_loss = float('inf')
    best_model = model
    for epoch in range(epochs):
        model.train(True)
        running_loss = 0.0
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        avg_train_loss = running_loss / len(train_loader)
        training_loss.append(avg_train_loss)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = inputs.to(device)
                labels = labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        validation_loss.append(avg_val_loss)
        if(avg_val_loss < best_loss):
            best_model = model
            best_loss = avg_val_loss
        if epoch % 100 == 0:
            print(f'Epoch {epoch+1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}')
    return training_loss, validation_loss, best_model, best_loss

# Create a data loader for XOR problem
def data_loader(input_dim=3, batch_size=4):
    # inputs
    number_array = np.array([np.array([i]) for i in range(0, 2**input_dim)], dtype=np.uint8)
    bit_array = np.unpackbits(number_array, axis=1)
    X = torch.from_numpy(bit_array.astype(np.float32)[:, (8-input_dim):])
    # labels
    y = np.zeros((1,2**input_dim), dtype=np.float32)
    inds = np.count_nonzero(X, axis=1) % 2 != 0
    y[0,inds] = 1.0
    y = torch.from_numpy(y.T)

    # Create n number of duplicate samples with added noise
    X_train = X.clone()
    y_train = y.clone()
    for i in range(1):
        noise = torch.randn(X.shape) * 0.1
        X_noisy = X + noise
        X_train = torch.cat((X_train, X_noisy), dim=0)
        y_train = torch.cat((y, y_train), dim=0)
    
    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    test_dataset = torch.utils.data.TensorDataset(X, y)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return X, y, train_loader, test_loader

def weights_init(model):
    for m in model.modules():
        if isinstance(m, nn.Linear):
            # initialize the weight tensor, here we use a normal distribution
            m.weight.data.normal_(0, 1)

def plot_analysis(model, train_loss, val_loss, inputs, outputs):
    # Predicted outputs
    ax1 = plt.subplot(212)
    ticklabels = []
    for i, x in enumerate(inputs):
        xlabel = np.array2string(x.cpu().detach().numpy(), formatter={'float kind': lambda x: "%.0f\n" % x}, separator="")
        ticklabels.append(xlabel[1:-2])
        l0, = ax1.plot(i, outputs[i].detach().numpy(), "x", mec="k", mew=1.25, ms=7)
        l1, = ax1.plot(i, model(x).cpu().detach().numpy()[0], "o", c="#d62758", mew=1, ms=4)
    ax1.set_xticks(np.arange(0, inputs.shape[0]))
    ax1.set_xticklabels(ticklabels)
    ax1.legend(handles=[l0,l1], labels=["Desired output", "learned output"], fontsize="medium", loc=5)
    ax1.set_xlabel("Input $x$")
    ax1.set_ylabel(r"Output $ y $")

    # Plot training and validation loss
    ax2 = plt.subplot(221)
    t0, = ax2.plot(train_loss)
    t1, = ax2.plot(val_loss)
    ax2.legend(handles=[t0,t1], labels=["Training loss", "Validation loss"], fontsize="medium", loc=1)
    ax2.set_xlabel("Epochs")
    ax2.set_ylabel("Loss")

    ax3 = plt.subplot(222)
    plt.show()


# Example usage
if __name__ == "__main__":
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    input_dim = 3
    epochs = 3000
    lr = 0.01
    best_loss = float('inf')
    
    model = XORModel(input_dim=input_dim, device=device)
    weights_init(model)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    inputs, labels, train_loader, val_loader = data_loader(input_dim=input_dim, batch_size=4)
    train_loss, val_loss, best_model, best_loss = train_model(model, criterion, optimizer, train_loader, val_loader, epochs, device)
    # plot
    print("Best loss: ", best_loss)
    plot_analysis(best_model, train_loss, val_loss, inputs.to(device), labels)