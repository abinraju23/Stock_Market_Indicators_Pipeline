# A reproducible run of the backtest, for anyone who does not want to install
# Python 3.12 and a scientific stack to read the results.
#
#   docker build -t stock-backtest .
#   docker run --rm -v "$(pwd)/backtest/results:/app/backtest/results" stock-backtest
#
# The default command runs the test suite and then the MACD backtest, so a
# container that produces results has necessarily passed the no-look-ahead test.

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backtest/ ./backtest/
COPY conftest.py pytest.ini ./

CMD ["sh", "-c", "pytest && python -m backtest.run_backtest --strategy macd"]
