"""
Visualization Module
---------------------
Creates professional, interactive charts using Plotly.
All charts are saved as HTML (interactive) and PNG (static).

Charts included:
1. Stock price history with volume
2. Technical indicators dashboard
3. Train/test split visualization
4. Model predictions comparison
5. Error analysis
6. Feature importance (RF)
7. LSTM training history
8. Correlation heatmap
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.utils.logger import get_logger
from pathlib import Path

logger = get_logger(__name__)

# Style constants
COLORS = {
    'actual': '#00D4FF',
    'lr': '#FF6B6B',
    'rf': '#51CF66',
    'lstm': '#FFD93D',
    'train': '#4ECDC4',
    'test': '#FF6B35',
    'grid': '#2D3436',
    'background': '#0F0F1A'
}


def save_figure(fig, save_dir: str, filename: str, interactive: bool = True):
    """Saves Plotly figure as HTML only — fast and reliable."""
    os.makedirs(save_dir, exist_ok=True)
    html_path = os.path.join(save_dir, f"{filename}.html")
    fig.write_html(html_path, auto_open=False)
    logger.info(f"Interactive chart saved: {html_path}")

def plot_stock_history(df: pd.DataFrame, save_dir: str = "reports/figures"):
    """Candlestick chart with volume — uses last 500 rows for performance."""

    df = df.tail(500).copy()  # Only last 500 trading days

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=('RELIANCE NSE — Price History (Last 500 Days)', 'Volume'),
        row_heights=[0.75, 0.25]
    )

    fig.add_trace(
        go.Candlestick(
            x=df['Date'],
            open=df['Open'], high=df['High'],
            low=df['Low'],   close=df['Close'],
            name='RELIANCE',
            increasing_line_color='#51CF66',
            decreasing_line_color='#FF6B6B'
        ), row=1, col=1
    )

    fig.add_trace(
        go.Bar(
            x=df['Date'], y=df['Volume'],
            name='Volume',
            marker_color='rgba(0,212,255,0.4)'
        ), row=2, col=1
    )

    fig.update_layout(
        template='plotly_dark',
        height=600,
        title='RELIANCE NSE — Historical Price & Volume',
        xaxis_rangeslider_visible=False,
        font=dict(family='Inter', size=13)
    )

    # Save HTML only — fast
    os.makedirs(save_dir, exist_ok=True)
    html_path = os.path.join(save_dir, "01_stock_history.html")
    fig.write_html(html_path, auto_open=False)
    logger.info(f"Interactive chart saved: {html_path}")
    return fig


def plot_technical_indicators(df: pd.DataFrame, save_dir: str = "reports/figures"):
    """4-panel technical indicators — uses last 500 rows for performance."""

    df = df.tail(500).copy()

    fig = make_subplots(
        rows=4, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        subplot_titles=(
            'Close Price + Bollinger Bands',
            'RSI (14)',
            'MACD',
            'ATR (14)'
        ),
        row_heights=[0.4, 0.2, 0.2, 0.2]
    )

    # Panel 1 — Price + Bollinger Bands
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['Close'],
        name='Close', line=dict(color='#00D4FF', width=1.5)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['BB_Upper'],
        name='BB Upper', line=dict(color='rgba(255,107,107,0.6)', dash='dash', width=1)
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['BB_Lower'],
        name='BB Lower', line=dict(color='rgba(255,107,107,0.6)', dash='dash', width=1),
        fill='tonexty', fillcolor='rgba(255,107,107,0.05)'
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['SMA_20'],
        name='SMA 20', line=dict(color='yellow', width=1, dash='dot')
    ), row=1, col=1)

    # Panel 2 — RSI
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['RSI'],
        name='RSI', line=dict(color='#FFD93D', width=1.5)
    ), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red",   opacity=0.6, row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", opacity=0.6, row=2, col=1)

    # Panel 3 — MACD (lines only, no bars)
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['MACD'],
        name='MACD', line=dict(color='#00D4FF', width=1.5)
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['MACD_Signal'],
        name='Signal', line=dict(color='orange', width=1.5)
    ), row=3, col=1)

    # Panel 4 — ATR
    fig.add_trace(go.Scatter(
        x=df['Date'], y=df['ATR'],
        name='ATR', line=dict(color='#FF6B35', width=1.5)
    ), row=4, col=1)

    fig.update_layout(
        template='plotly_dark',
        height=800,
        title='RELIANCE — Technical Indicators (Last 500 Days)',
        font=dict(family='Inter', size=12),
        showlegend=True
    )

    # Save HTML only — fast
    os.makedirs(save_dir, exist_ok=True)
    html_path = os.path.join(save_dir, "02_technical_indicators.html")
    fig.write_html(html_path, auto_open=False)
    logger.info(f"Interactive chart saved: {html_path}")
    return fig

def plot_model_predictions(dates_test, y_test, predictions: dict,
                           dates_train=None, y_train=None,
                           save_dir: str = "reports/figures"):
    """Overlays all model predictions against actual prices."""
    fig = go.Figure()

    color_map = {
        'Linear Regression': COLORS['lr'],
        'Random Forest': COLORS['rf'],
        'LSTM': COLORS['lstm']
    }

    if dates_train is not None and y_train is not None:
        fig.add_trace(go.Scatter(
            x=dates_train, y=y_train, name='Train (Actual)',
            line=dict(color='rgba(78,205,196,0.4)', width=1)
        ))

    fig.add_trace(go.Scatter(
        x=dates_test, y=y_test, name='Test (Actual)',
        line=dict(color=COLORS['actual'], width=2.5)
    ))

    for model_name, preds in predictions.items():
        fig.add_trace(go.Scatter(
            x=dates_test, y=preds,
            name=f'{model_name} (Predicted)',
            line=dict(color=color_map.get(model_name, 'white'), width=1.5, dash='dash')
        ))

    fig.update_layout(
        template='plotly_dark', height=600,
        title='RELIANCE Stock Price — Actual vs Predicted (All Models)',
        xaxis_title='Date',
        yaxis_title='Stock Price (₹)',
        font=dict(family='Inter', size=13),
        legend=dict(x=0.01, y=0.99, bgcolor='rgba(0,0,0,0.5)')
    )
    save_figure(fig, save_dir, "03_model_predictions")
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 20,
                            save_dir: str = "reports/figures"):
    """Horizontal bar chart of top N feature importances from Random Forest."""
    top_features = importance_df.head(top_n)

    fig = go.Figure(go.Bar(
        x=top_features['Importance'],
        y=top_features['Feature'],
        orientation='h',
        marker=dict(
            color=top_features['Importance'],
            colorscale='Viridis',
            showscale=True
        )
    ))

    fig.update_layout(
        template='plotly_dark', height=600,
        title=f'Random Forest — Top {top_n} Most Important Features',
        xaxis_title='Feature Importance Score',
        yaxis=dict(autorange='reversed'),
        font=dict(family='Inter', size=12)
    )
    save_figure(fig, save_dir, "04_feature_importance")
    return fig


def plot_metrics_comparison(comparison_df: pd.DataFrame, save_dir: str = "reports/figures"):
    """Grouped bar chart comparing all models across all metrics."""
    metrics = ['MAE (INR)', 'RMSE (INR)', 'MAPE (%)']
    colors_list = [COLORS['lr'], COLORS['rf'], COLORS['lstm']]

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=metrics)

    for i, metric in enumerate(metrics):
        fig.add_trace(
            go.Bar(
                x=comparison_df.index.tolist(),
                y=comparison_df[metric].tolist(),
                name=metric,
                marker_color=colors_list,
                showlegend=False
            ),
            row=1, col=i + 1
        )

    fig.update_layout(
        template='plotly_dark', height=450,
        title='Model Performance Comparison — RELIANCE Stock Prediction',
        font=dict(family='Inter', size=12)
    )
    save_figure(fig, save_dir, "05_model_comparison")
    return fig


def plot_lstm_training_history(history, save_dir: str = "reports/figures"):
    """Plots LSTM training loss curve."""
    epochs = list(range(1, len(history.history['loss']) + 1))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=epochs, y=history.history['loss'],
                             name='Training Loss', line=dict(color=COLORS['actual'])))
    fig.add_trace(go.Scatter(x=epochs, y=history.history['val_loss'],
                             name='Validation Loss', line=dict(color=COLORS['lstm'], dash='dash')))

    fig.update_layout(
        template='plotly_dark', height=400,
        title='LSTM Training History — Loss Curve',
        xaxis_title='Epoch', yaxis_title='Huber Loss',
        font=dict(family='Inter', size=12)
    )
    save_figure(fig, save_dir, "06_lstm_training_history")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame, save_dir: str = "reports/figures"):
    """Correlation heatmap of all features."""
    exclude = ['Date']
    numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in exclude]
    corr = df[numeric_cols].corr()

    fig = px.imshow(
        corr,
        color_continuous_scale='RdBu_r',
        zmin=-1, zmax=1,
        title='Feature Correlation Heatmap',
        template='plotly_dark',
        height=900
    )
    fig.update_layout(font=dict(family='Inter', size=10))
    save_figure(fig, save_dir, "07_correlation_heatmap")
    return fig