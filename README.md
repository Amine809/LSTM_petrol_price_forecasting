# ⛽ **Advanced Petrol Price Forecasting System**

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production-success.svg)

**A sophisticated deep learning system for predicting petrol prices using advanced LSTM architectures with ensemble learning**

[Features](#-features) • [Installation](#-installation) • [Usage](#-usage) • [Model Architecture](#-model-architecture) • [Results](#-results) • [Contributing](#-contributing)

</div>

---

## 📋 **Table of Contents**

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Architecture](#-model-architecture)
- [Performance Metrics](#-performance-metrics)
- [Results](#-results)
- [Visualizations](#-visualizations)
- [Future Predictions](#-future-predictions)
- [Interactive Interface](#-interactive-interface)
- [Technical Details](#-technical-details)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🎯 **Overview**

This project implements a state-of-the-art **petrol price forecasting system** using multiple Long Short-Term Memory (LSTM) neural network architectures. The system combines three different LSTM models into an ensemble approach to achieve superior prediction accuracy and robustness.

### **Key Highlights**

- 🔬 **Multiple Model Architectures**: Basic LSTM, Bidirectional LSTM, and Attention-based LSTM
- 🎯 **Ensemble Learning**: Combines predictions from all models for improved accuracy
- 📊 **Comprehensive Evaluation**: Multiple metrics including RMSE, MAE, R², MAPE, and Direction Accuracy
- 🎨 **Rich Visualizations**: Training history, predictions, error analysis, and model comparisons
- 🚀 **Interactive Interface**: Gradio-based web interface for easy interaction
- 🔮 **Future Forecasting**: Predict prices up to 90 days in advance
- 🎯 **Custom Predictions**: Input your own historical sequence for predictions

---

## ✨ **Features**

### 🔹 **Core Capabilities**

| Feature | Description |
|---------|-------------|
| **Multi-Model Training** | Train three different LSTM architectures simultaneously |
| **Ensemble Prediction** | Average predictions from all models for robustness |
| **Early Stopping** | Automatic training termination to prevent overfitting |
| **Learning Rate Scheduling** | Adaptive learning rate adjustment during training |
| **Data Preprocessing** | Automatic outlier removal and normalization |
| **Comprehensive Metrics** | RMSE, MAE, R², MAPE, and Direction Accuracy |

### 🔹 **Advanced Features**

- 📈 **Time Series Forecasting**: Predict future petrol prices with high accuracy
- 🎨 **Interactive Dashboard**: Beautiful Gradio interface with multiple tabs
- 📊 **Real-time Visualizations**: Dynamic plots and charts
- 🔍 **Error Analysis**: Detailed error distribution and analysis
- 💾 **Model Persistence**: Save trained models for future use
- 🎯 **Custom Input Support**: Predict from your own historical data

---

## 🏗️ **Architecture**

### **System Architecture Overview**

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Preprocessing                        │
│  • Load CSV data                                             │
│  • Remove missing values                                     │
│  • Outlier removal                                           │
│  • MinMaxScaler normalization                                │
│  • Train/Test split (70/30)                                 │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Sequence Creation (Time Step = 100)            │
│  • Create sliding windows                                    │
│  • Reshape for LSTM input                                    │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│                    Model Training                           │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │ Basic LSTM   │  │ Bidirectional│  │ Attention    │      │
│  │ (3 layers)   │  │ LSTM (2 dir)  │  │ LSTM         │      │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘      │
│         │                  │                  │              │
│         └──────────────────┴──────────────────┘              │
│                          │                                   │
│                          ▼                                   │
│                  Ensemble Prediction                         │
│              (Average of all models)                         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────────┐
│              Evaluation & Visualization                     │
│  • Calculate metrics                                        │
│  • Generate predictions                                     │
│  • Create visualizations                                    │
│  • Build interactive interface                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 **Installation**

### **Prerequisites**

- Python 3.8 or higher
- pip package manager
- (Optional) CUDA-enabled GPU for faster training

### **Step 1: Clone the Repository**

```bash
git clone https://github.com/yourusername/amine_ltsm_petrol.git
cd amine_ltsm_petrol
```

### **Step 2: Install Dependencies**

```bash
pip install -r requirements.txt
```

Or install manually:

```bash
pip install torch torchvision torchaudio
pip install pandas numpy matplotlib seaborn scikit-learn
pip install gradio
```

### **Step 3: Prepare Your Data**

Place your `train_data.csv` file in the project directory with the following structure:

| Date | Petrol (USD) |
|------|-------------|
| 2020-01-01 | 50.25 |
| 2020-01-02 | 51.30 |
| ... | ... |

---

## 📖 **Usage**

### **Option 1: Jupyter Notebook (Recommended)**

1. Open the notebook:
```bash
jupyter notebook lstm_petrol_forecasting_price.ipynb
```

2. Run all cells sequentially (Cell → Run All)

3. The notebook will:
   - Load and preprocess data
   - Train three LSTM models
   - Evaluate performance
   - Generate visualizations
   - Launch the Gradio interface

### **Option 2: Python Script**

```python
# Run the notebook programmatically
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

with open('lstm_petrol_forecasting_price.ipynb') as f:
    nb = nbformat.read(f, as_version=4)

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
ep.preprocess(nb, {'metadata': {'path': './'}})
```

### **Option 3: Interactive Interface**

Once the notebook is executed, the Gradio interface will launch automatically. Access it via:

- **Local URL**: `http://127.0.0.1:7860`
- **Public URL**: (Provided in notebook output)

---

## 🧠 **Model Architecture**

### **1. Basic LSTM Model**

```
Input Layer (100 time steps, 1 feature)
    ↓
LSTM Layer 1 (64 units) + Dropout (0.2)
    ↓
LSTM Layer 2 (64 units) + Dropout (0.2)
    ↓
LSTM Layer 3 (64 units) + Dropout (0.2)
    ↓
Dense Layer (1 unit)
    ↓
Output (Predicted Price)
```

**Characteristics:**
- Sequential processing of time series
- Three stacked LSTM layers for deep learning
- Dropout regularization to prevent overfitting
- Best for: General time series prediction

### **2. Bidirectional LSTM Model**

```
Input Layer (100 time steps, 1 feature)
    ↓
Bidirectional LSTM (64 units × 2 directions)
    ↓
Concatenation (128 total units)
    ↓
Dense Layer (1 unit)
    ↓
Output (Predicted Price)
```

**Characteristics:**
- Processes data in both forward and backward directions
- Captures context from past and future simultaneously
- 128 total units (64 forward + 64 backward)
- Best for: Understanding complete sequence context

### **3. Attention LSTM Model**

```
Input Layer (100 time steps, 1 feature)
    ↓
LSTM Layer 1 (64 units) + Dropout (0.2)
    ↓
LSTM Layer 2 (64 units) + Dropout (0.2)
    ↓
Attention Mechanism (Learns important time steps)
    ↓
Context Vector (Weighted sum)
    ↓
Dense Layer (1 unit)
    ↓
Output (Predicted Price)
```

**Characteristics:**
- Attention mechanism focuses on important time steps
- Automatically learns which patterns matter most
- Improved interpretability
- Best for: Identifying critical price movements

### **4. Ensemble Model**

```
┌─────────────────┐
│  Basic LSTM     │
│  Predictions    │
└────────┬────────┘
         │
┌────────▼────────┐
│ Bidirectional   │  ──┐
│ LSTM Predictions│    │
└────────┬────────┘    │
         │             │ Average
┌────────▼────────┐    │
│  Attention LSTM │    │
│  Predictions    │  ──┘
└────────┬────────┘
         │
    ┌────▼────┐
    │Ensemble │
    │Prediction│
    └─────────┘
```

**Method:** Simple averaging of predictions from all three models

**Advantages:**
- ✅ Reduces individual model bias
- ✅ More robust predictions
- ✅ Lower variance in results
- ✅ Better generalization

---

## 📊 **Performance Metrics**

### **Evaluation Metrics Used**

| Metric | Formula | Description |
|--------|---------|-------------|
| **RMSE** | √(Σ(y_true - y_pred)²/n) | Root Mean Squared Error - Overall prediction accuracy |
| **MAE** | Σ\|y_true - y_pred\|/n | Mean Absolute Error - Average absolute deviation |
| **R² Score** | 1 - (SS_res/SS_tot) | Coefficient of Determination - Variance explained |
| **MAPE** | (100/n) × Σ\|(y_true - y_pred)/y_true\| | Mean Absolute Percentage Error - Percentage-based error |
| **Direction Accuracy** | % of correct trend predictions | Ability to predict price direction |

### **Model Performance Summary**

Based on test set evaluation:

| Model | RMSE | MAE | R² Score | MAPE (%) |
|-------|------|-----|----------|----------|
| **Basic LSTM** | 2.569 | 2.119 | 0.831 | 1.79 |
| **Bidirectional LSTM** | **1.376** | **1.098** | **0.952** | **0.93** |
| **Attention LSTM** | 6.387 | 5.300 | -0.044 | 4.61 |
| **Ensemble** | 2.340 | 1.930 | 0.860 | 1.65 |

**🏆 Best Model:** Bidirectional LSTM achieves the lowest RMSE and highest R² score.

---

## 📈 **Results**

### **Training Performance**

All models were trained with:
- **Epochs**: 100 (with early stopping)
- **Batch Size**: 64
- **Learning Rate**: 0.001 (with ReduceLROnPlateau scheduler)
- **Optimizer**: Adam
- **Loss Function**: Mean Squared Error (MSE)

### **Key Achievements**

✅ **High Accuracy**: R² score > 0.95 for Bidirectional LSTM  
✅ **Low Error**: RMSE < 1.4 for best model  
✅ **Low MAPE**: < 1% mean absolute percentage error  
✅ **Robust Predictions**: Ensemble model provides stable forecasts  

### **Sample Predictions**

The system can predict:
- **Next Day Price**: Immediate forecast
- **30-Day Forecast**: Short-term predictions
- **90-Day Forecast**: Extended predictions (longer range)

---

## 🎨 **Visualizations**

The notebook generates comprehensive visualizations:

### **1. Training History**
- Train vs Validation loss curves for each model
- Learning rate schedule visualization
- Early stopping indicators

### **2. Prediction Comparisons**
- Actual vs Predicted prices for training and test sets
- Side-by-side model comparisons
- Ensemble predictions overlay

### **3. Error Analysis**
- Error distribution histograms
- Residual plots
- Error statistics by model

### **4. Model Performance Comparison**
- Bar charts comparing RMSE, MAE, R², MAPE
- Direction accuracy metrics
- Training time comparisons

### **5. Future Predictions**
- Historical data with future forecasts
- Confidence intervals (if implemented)
- Trend analysis

---

## 🔮 **Future Predictions**

### **How It Works**

The system uses an iterative prediction approach:

```
1. Take last 100 days of data
2. Predict next day's price
3. Append prediction to sequence
4. Shift window forward
5. Repeat for desired number of days
```

### **Example Prediction**

For a 30-day forecast:

```
Day 1:  $120.89
Day 2:  $120.64
Day 3:  $120.52
...
Day 30: $125.93

Average: $124.66
Range: $123.26 - $125.93
```

---

## 🖥️ **Interactive Interface**

### **Gradio Dashboard Features**

The interactive interface includes **6 main tabs**:

#### **📊 Dashboard Tab**
- Model performance overview
- Training history plots
- Prediction comparisons
- Performance metrics table

#### **🔮 Future Predictions Tab**
- Select model and number of days
- Generate future price forecasts
- Visual timeline with predictions
- Detailed prediction table

#### **🎯 Custom Prediction Tab**
- Input your own 100-day price sequence
- Get predictions from all models
- Compare model outputs
- Visual comparison charts

#### **📈 Data Analysis Tab**
- Dataset statistics
- Price distribution
- Time series plot
- Sample data preview

#### **🏗️ Model Architecture Tab**
- Detailed architecture descriptions
- Model comparison
- Training details
- Evaluation metrics explanation

#### **ℹ️ About Tab**
- Project overview
- Features list
- Technology stack
- Usage instructions

---

## 🔧 **Technical Details**

### **Hyperparameters**

```python
# Model Configuration
input_size = 1
hidden_size = 64
num_layers = 3 (Basic LSTM) / 2 (Bidirectional & Attention)
dropout = 0.2
time_step = 100

# Training Configuration
epochs = 100
batch_size = 64
learning_rate = 0.001
optimizer = Adam
loss_function = MSE
early_stopping_patience = 20
```

### **Data Preprocessing**

1. **Loading**: Read CSV file with Date and Petrol columns
2. **Cleaning**: Remove missing values (2 missing values removed)
3. **Outlier Removal**: Remove prices > $160 (outliers beyond normal range)
4. **Normalization**: MinMaxScaler (0, 1) for neural network compatibility
5. **Splitting**: 70% training, 30% testing
6. **Sequence Creation**: 100-day sliding windows

### **Training Process**

1. **Initialization**: Model weights initialized randomly
2. **Forward Pass**: Input sequence through LSTM layers
3. **Loss Calculation**: MSE between predictions and actual values
4. **Backward Pass**: Gradient computation and backpropagation
5. **Optimization**: Adam optimizer updates weights
6. **Validation**: Evaluate on test set every epoch
7. **Early Stopping**: Stop if validation loss doesn't improve for 20 epochs
8. **Learning Rate Scheduling**: Reduce LR when validation loss plateaus

### **Device Configuration**

- **Automatic Detection**: Uses CUDA if available, otherwise CPU
- **GPU Acceleration**: Significantly faster training on GPU
- **CPU Fallback**: Fully functional on CPU (slower)

---

## 🎓 **How It Works: Step-by-Step**

### **1. Data Loading & Preprocessing**
```python
# Load data
df = pd.read_csv("train_data.csv")

# Clean data
df = df.dropna()
df = df[df.Petrol < 160]  # Remove outliers

# Normalize
scaler = MinMaxScaler()
df_scaled = scaler.fit_transform(df[['Petrol']])
```

### **2. Sequence Creation**
```python
# Create 100-day sequences
X_train, y_train = create_dataset(train_data, time_step=100)
# Shape: (samples, 100, 1)
```

### **3. Model Training**
```python
# Initialize model
model = BidirectionalLSTM(input_size=1, hidden_size=64)

# Train with early stopping
model, history = train_model(model, X_train, y_train, ...)
```

### **4. Prediction**
```python
# Generate predictions
predictions = model(X_test_tensor)

# Inverse transform
predictions_original = scaler.inverse_transform(predictions)
```

### **5. Evaluation**
```python
# Calculate metrics
metrics = calculate_metrics(y_true, y_pred)
# Returns: RMSE, MAE, R², MAPE, Direction Accuracy
```

---

## 💡 **Use Cases**

### **1. Fuel Companies**
- Price planning and strategy
- Inventory management
- Market analysis

### **2. Economists & Analysts**
- Market trend analysis
- Economic forecasting
- Policy impact assessment

### **3. Consumers**
- Budget planning for fuel costs
- Optimal purchase timing
- Cost prediction

### **4. Investors**
- Trading decisions for energy markets
- Portfolio management
- Risk assessment

### **5. Researchers**
- Time series analysis studies
- LSTM model experimentation
- Ensemble learning research

---

## 🛠️ **Dependencies**

### **Core Libraries**

```python
torch>=2.0.0          # Deep learning framework
pandas>=1.5.0         # Data manipulation
numpy>=1.23.0         # Numerical computations
matplotlib>=3.6.0     # Plotting
seaborn>=0.12.0       # Statistical visualization
scikit-learn>=1.2.0   # ML metrics
gradio>=3.0.0         # Interactive interface
```

### **Installation Command**

```bash
pip install torch pandas numpy matplotlib seaborn scikit-learn gradio
```

---

## 🐛 **Troubleshooting**

### **Common Issues**

#### **Issue 1: CUDA Out of Memory**
```python
# Solution: Reduce batch size
batch_size = 32  # Instead of 64
```

#### **Issue 2: Data File Not Found**
```python
# Ensure train_data.csv is in the correct path
# Update path in Cell 1:
df1 = pd.read_csv("path/to/train_data.csv")
```

#### **Issue 3: Gradio Interface Not Launching**
```python
# Check if Gradio is installed
pip install gradio --upgrade

# Or set share=False for local only
demo.launch(share=False)
```

#### **Issue 4: Model Training Too Slow**
- Use GPU if available
- Reduce number of epochs
- Reduce time_step parameter
- Use smaller hidden_size

---

## 📝 **Notes & Best Practices**

### **Data Requirements**
- ✅ Minimum 200-300 data points for reliable training
- ✅ Consistent time intervals (daily recommended)
- ✅ Remove obvious outliers before training
- ✅ Ensure no large gaps in time series

### **Model Selection**
- **Bidirectional LSTM**: Best overall performance
- **Basic LSTM**: Good baseline, faster training
- **Attention LSTM**: Best for identifying important patterns
- **Ensemble**: Most robust, recommended for production

### **Hyperparameter Tuning**
- **hidden_size**: Increase for complex patterns (32-128)
- **num_layers**: More layers = more capacity but slower (2-4)
- **dropout**: Prevent overfitting (0.1-0.3)
- **time_step**: Balance between context and data availability (50-200)

---

## 🚧 **Future Enhancements**

### **Planned Features**
- [ ] Real-time data integration via API
- [ ] Confidence intervals for predictions
- [ ] Multi-step ahead prediction improvements
- [ ] External factors integration (economic indicators)
- [ ] Advanced ensemble methods (weighted averaging)
- [ ] Model versioning and comparison
- [ ] Automated hyperparameter tuning
- [ ] RESTful API for predictions
- [ ] Docker containerization
- [ ] Cloud deployment scripts

### **Research Directions**
- Transformer-based models
- Hybrid CNN-LSTM architectures
- Bayesian neural networks
- Uncertainty quantification

---

## 🤝 **Contributing**

Contributions are welcome! Here's how you can help:

### **Ways to Contribute**

1. **Report Bugs**: Open an issue with detailed description
2. **Suggest Features**: Propose new features or improvements
3. **Submit Pull Requests**: Implement new features or fix bugs
4. **Improve Documentation**: Enhance README or add examples
5. **Share Results**: Test on different datasets and share results

---

## 📄 **License**

This project is licensed under the **MIT License** - see the LICENSE file for details.

---

## 👨‍💻 **Author**

**Amine**

- 📧 Email: aminkarmous2000@gmail.com

---

## 🙏 **Acknowledgments**

- **PyTorch Team** for the excellent deep learning framework
- **Gradio Team** for the amazing interactive interface library
- **Scikit-learn** for comprehensive ML utilities
- **Open Source Community** for continuous improvements

---

## 📚 **References**

### **Papers & Articles**
- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
- Graves, A. (2012). Supervised Sequence Labelling with Recurrent Neural Networks.
- Bahdanau, D., et al. (2014). Neural Machine Translation by Jointly Learning to Align and Translate.

### **Documentation**
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Gradio Documentation](https://gradio.app/docs/)
- [LSTM Explained](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)

---

## ⭐ **Star History**

If you find this project useful, please consider giving it a ⭐!

---

<div align="center">

### **Made with ❤️ using PyTorch and Gradio**

**Happy Forecasting! 🚀📈**

[⬆ Back to Top](#-advanced-petrol-price-forecasting-system)

</div>

---

---

**Last Updated**: 2024  
**Version**: 1.0.0  
**Status**: ✅ Production Ready

