from flask import Flask, render_template, request, send_file
from datetime import datetime
import yfinance as yf
import numpy as np
import pandas as pd
import plotly.graph_objs as go
from io import BytesIO
import traceback
import os

app = Flask(__name__)

def calculate_implied_volatility(ticker, period='1y'):
    """Calculate implied volatility for a given ticker"""
    stock = yf.Ticker(ticker)
    hist = stock.history(period=period)
    
    if hist.empty:
        return None
    
    # Calculate daily returns
    hist['Returns'] = hist['Close'].pct_change()
    
    # Calculate historical volatility (annualized)
    volatility = hist['Returns'].std() * np.sqrt(252)
    
    return volatility

def calculate_sigma_moves(current_price, volatility, days):
    """Calculate 1-sigma and 2-sigma moves"""
    time_factor = np.sqrt(days / 365)
    one_sigma_move = current_price * volatility * time_factor
    two_sigma_move = current_price * volatility * time_factor * 2
    
    return one_sigma_move, two_sigma_move

@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    chart_html = None
    data_date = None
    error_message = None
    
    if request.method == 'POST':
        tickers_input = request.form.get('tickers', '')
        selected_timeframe = request.form.get('timeframe', '1d')
        candle_interval = request.form.get('candle_interval', '1d')
        
        tickers = [t.strip().upper() for t in tickers_input.split(',') if t.strip()]
        
        # Timeframe mapping
        timeframe_days = {
            '1d': 1,
            '1w': 7,
            '2w': 14,
            '1m': 30,
            '2m': 60,
            '3m': 90,
            '6m': 180,
            '1y': 365
        }
        
        days = timeframe_days.get(selected_timeframe, 1)
        
        # Get current date
        data_date = datetime.now().strftime('%B %d, %Y')
        
        for ticker in tickers:
            try:
                stock = yf.Ticker(ticker)
                hist_1d = stock.history(period='1d')
                
                # CHECK: Make sure we got data
                if hist_1d.empty or len(hist_1d) == 0:
                    print(f"WARNING: No data returned for {ticker}")
                    error_message = f"Unable to fetch data for {ticker}. Please verify the ticker symbol."
                    continue
                
                current_price = hist_1d['Close'].iloc[-1]
                
                # Calculate implied volatility
                iv = calculate_implied_volatility(ticker)
                
                if iv is None:
                    print(f"WARNING: Could not calculate IV for {ticker}")
                    error_message = f"Insufficient historical data for {ticker}"
                    continue
                
                # Calculate sigma moves for the selected timeframe
                one_sigma, two_sigma = calculate_sigma_moves(current_price, iv, days)
                
                result = {
                    'ticker': ticker,
                    'current_price': round(current_price, 2),
                    'timeframe': selected_timeframe,
                    'iv': round(iv * 100, 2),
                    'one_sigma_dollar': round(one_sigma, 2),
                    'one_sigma_percent': round((one_sigma / current_price) * 100, 2),
                    'two_sigma_dollar': round(two_sigma, 2),
                    'two_sigma_percent': round((two_sigma / current_price) * 100, 2),
                    'upper_1sigma': round(current_price + one_sigma, 2),
                    'lower_1sigma': round(current_price - one_sigma, 2),
                    'upper_2sigma': round(current_price + two_sigma, 2),
                    'lower_2sigma': round(current_price - two_sigma, 2)
                }
                
                results.append(result)
                
            except Exception as e:
                error_details = traceback.format_exc()
                print(f"ERROR processing {ticker}:\n{error_details}")
                error_message = f"Error processing {ticker}: {str(e)}"
                continue
        
        # Create candlestick chart
        if tickers and results:  # Only create chart if we have results
            try:
                # Determine period for chart based on timeframe
                period_map = {
                    '1d': '5d',
                    '1w': '1mo',
                    '2w': '1mo',
                    '1m': '3mo',
                    '2m': '6mo',
                    '3m': '6mo',
                    '6m': '1y',
                    '1y': '2y'
                }
                chart_period = period_map.get(selected_timeframe, '1mo')
                
                fig = go.Figure()
                
                # Create candlestick chart for each ticker
                for ticker in tickers:
                    stock = yf.Ticker(ticker)
                    hist = stock.history(period=chart_period, interval=candle_interval)
                    
                    if hist.empty:
                        print(f"WARNING: No chart data for {ticker}")
                        continue
                    
                    if len(tickers) == 1:
                        # If only one ticker, show candlestick chart
                        fig.add_trace(go.Candlestick(
                            x=hist.index,
                            open=hist['Open'],
                            high=hist['High'],
                            low=hist['Low'],
                            close=hist['Close'],
                            name=ticker,
                            increasing_line_color='#26a69a',
                            decreasing_line_color='#ef5350'
                        ))
                    else:
                        # If multiple tickers, show line chart for comparison
                        fig.add_trace(go.Scatter(
                            x=hist.index,
                            y=hist['Close'],
                            mode='lines',
                            name=ticker,
                            line=dict(width=2)
                        ))
                
                chart_title = 'Candlestick Chart' if len(tickers) == 1 else 'Stock Price Comparison'
                
                # Add volume bar chart for single ticker
                if len(tickers) == 1:
                    stock = yf.Ticker(tickers[0])
                    hist = stock.history(period=chart_period, interval=candle_interval)
                    
                    if not hist.empty:
                        colors = ['#26a69a' if row['Close'] >= row['Open'] else '#ef5350' 
                                 for _, row in hist.iterrows()]
                        
                        fig.add_trace(go.Bar(
                            x=hist.index,
                            y=hist['Volume'],
                            name='Volume',
                            marker_color=colors,
                            yaxis='y2',
                            opacity=0.4
                        ))
                        
                        # Updated layout with smaller volume bars
                        fig.update_layout(
                            title=chart_title,
                            xaxis_title='Date',
                            yaxis_title='Price (USD)',
                            hovermode='x unified',
                            template='plotly_dark',
                            height=600,
                            xaxis_rangeslider_visible=False,
                            yaxis=dict(
                                domain=[0.25, 1]  # Price chart takes 75% of height
                            ),
                            yaxis2=dict(
                                title='Volume',
                                domain=[0, 0.2],  # Volume takes only 20% at bottom
                                showgrid=False
                            )
                        )
                else:
                    fig.update_layout(
                        title=chart_title,
                        xaxis_title='Date',
                        yaxis_title='Price (USD)',
                        hovermode='x unified',
                        template='plotly_dark',
                        height=600,
                        xaxis_rangeslider_visible=False
                    )
                
                chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')
                
            except Exception as e:
                error_details = traceback.format_exc()
                print(f"ERROR creating chart:\n{error_details}")
                error_message = f"Error creating chart: {str(e)}"
    
    return render_template('index.html', results=results, chart=chart_html, data_date=data_date, error=error_message)

@app.route('/download_csv', methods=['POST'])
def download_csv():
    """Download results as CSV"""
    data = request.form.get('csv_data')
    
    if data:
        # Create CSV file in memory
        output = BytesIO()
        output.write(data.encode('utf-8'))
        output.seek(0)
        
        return send_file(
            output,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'stock_analysis_{datetime.now().strftime("%Y%m%d")}.csv'
        )
    
    return "No data to download", 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
