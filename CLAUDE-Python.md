# Python Best Practices - CLAUDE Guide

## Code Style & Formatting

### PEP 8 Compliance
- Follow PEP 8 style guide rigorously
- Use 4 spaces for indentation (never tabs)
- Maximum line length: 79 characters for code, 72 for docstrings/comments
- Use snake_case for functions and variables, PascalCase for classes
- Constants in UPPER_CASE

### Import Organization
```python
# Standard library imports
import os
import sys

# Third-party imports
import numpy as np
import pandas as pd

# Local application imports
from .models import UserModel
from .utils import helper_function
```

## Type Hints & Documentation

### Type Annotations
```python
from typing import List, Dict, Optional, Union, Tuple

def process_data(
    data: List[Dict[str, any]],
    threshold: float = 0.5,
    config: Optional[Dict[str, any]] = None
) -> Tuple[List[str], int]:
    """
    Process data based on threshold.

    Args:
        data: List of data dictionaries to process
        threshold: Minimum threshold value (default: 0.5)
        config: Optional configuration dictionary

    Returns:
        Tuple containing processed results and count

    Raises:
        ValueError: If threshold is not between 0 and 1
    """
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be between 0 and 1")

    # Implementation here
    pass
```

### Docstrings
- Use Google or NumPy style docstrings
- Document all public modules, classes, functions
- Include Args, Returns, Raises sections

## Best Practices

### 1. Use Context Managers
```python
# Good
with open('file.txt', 'r') as f:
    content = f.read()

# Bad
f = open('file.txt', 'r')
content = f.read()
f.close()
```

### 2. List Comprehensions & Generator Expressions
```python
# Good - readable and Pythonic
squares = [x**2 for x in range(10) if x % 2 == 0]

# For large datasets, use generators
squares_gen = (x**2 for x in range(1000000) if x % 2 == 0)
```

### 3. Exception Handling
```python
# Good - specific exceptions
try:
    result = risky_operation()
except ValueError as e:
    logger.error(f"Value error occurred: {e}")
    raise
except Exception as e:
    logger.exception("Unexpected error")
    raise

# Bad - bare except
try:
    result = risky_operation()
except:
    pass
```

### 4. String Formatting
```python
# Best - f-strings (Python 3.6+)
name = "Alice"
age = 30
message = f"Hello, {name}! You are {age} years old."

# Good - format method
message = "Hello, {}! You are {} years old.".format(name, age)

# Avoid - old style
message = "Hello, %s! You are %d years old." % (name, age)
```

### 5. Use Pathlib for File Operations
```python
from pathlib import Path

# Good
data_dir = Path("data")
file_path = data_dir / "input.csv"

if file_path.exists():
    content = file_path.read_text()

# Avoid
import os
file_path = os.path.join("data", "input.csv")
```

### 6. Proper Use of Collections
```python
from collections import defaultdict, Counter, namedtuple

# defaultdict for grouping
groups = defaultdict(list)
for item in items:
    groups[item.category].append(item)

# Counter for counting
word_counts = Counter(words)

# namedtuple for simple data structures
Point = namedtuple('Point', ['x', 'y'])
p = Point(10, 20)
```

### 7. Enumerate and Zip
```python
# Good - use enumerate
for i, value in enumerate(items):
    print(f"Index {i}: {value}")

# Good - use zip for parallel iteration
for name, score in zip(names, scores):
    print(f"{name}: {score}")
```

### 8. Avoid Mutable Default Arguments
```python
# Bad
def append_to_list(item, my_list=[]):
    my_list.append(item)
    return my_list

# Good
def append_to_list(item, my_list=None):
    if my_list is None:
        my_list = []
    my_list.append(item)
    return my_list
```

## Object-Oriented Programming

### Class Design
```python
from dataclasses import dataclass
from abc import ABC, abstractmethod

@dataclass
class User:
    """User data class with automatic __init__, __repr__, etc."""
    name: str
    email: str
    age: int

    def __post_init__(self):
        """Validation after initialization."""
        if self.age < 0:
            raise ValueError("Age cannot be negative")

class BaseProcessor(ABC):
    """Abstract base class for processors."""

    @abstractmethod
    def process(self, data):
        """Process data - must be implemented by subclasses."""
        pass

    def validate(self, data):
        """Common validation logic."""
        if not data:
            raise ValueError("Data cannot be empty")
```

### Properties and Descriptors
```python
class Temperature:
    def __init__(self, celsius):
        self._celsius = celsius

    @property
    def celsius(self):
        return self._celsius

    @celsius.setter
    def celsius(self, value):
        if value < -273.15:
            raise ValueError("Temperature below absolute zero")
        self._celsius = value

    @property
    def fahrenheit(self):
        return self._celsius * 9/5 + 32
```

## Testing

### Unit Tests with pytest
```python
import pytest
from mymodule import calculate_total

def test_calculate_total_with_valid_input():
    """Test calculation with valid input."""
    result = calculate_total([10, 20, 30])
    assert result == 60

def test_calculate_total_with_empty_list():
    """Test calculation with empty list."""
    result = calculate_total([])
    assert result == 0

def test_calculate_total_raises_on_invalid_input():
    """Test that invalid input raises appropriate error."""
    with pytest.raises(TypeError):
        calculate_total("not a list")

@pytest.fixture
def sample_data():
    """Fixture providing sample data for tests."""
    return {"key": "value", "items": [1, 2, 3]}
```

## Performance Optimization

### 1. Use Built-in Functions
```python
# Fast - built-in
total = sum(numbers)
maximum = max(numbers)

# Slower - manual loop
total = 0
for n in numbers:
    total += n
```

### 2. Use Sets for Membership Testing
```python
# Fast - O(1) lookup
allowed = {'admin', 'user', 'guest'}
if role in allowed:
    process_role(role)

# Slow - O(n) lookup
allowed = ['admin', 'user', 'guest']
if role in allowed:
    process_role(role)
```

### 3. Profile Before Optimizing
```python
import cProfile
import pstats

def main():
    # Your code here
    pass

if __name__ == "__main__":
    profiler = cProfile.Profile()
    profiler.enable()
    main()
    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)
```

## Data Science & Machine Learning

### NumPy & Pandas Best Practices
```python
import numpy as np
import pandas as pd

# Vectorized operations (fast)
df['total'] = df['price'] * df['quantity']

# Avoid iterating rows (slow)
# for idx, row in df.iterrows():  # Don't do this
#     df.at[idx, 'total'] = row['price'] * row['quantity']

# Use .loc and .iloc for indexing
subset = df.loc[df['age'] > 30, ['name', 'email']]

# Method chaining for readability
result = (df
    .dropna()
    .query('age > 18')
    .groupby('category')
    .agg({'sales': 'sum', 'quantity': 'mean'})
    .reset_index()
)
```

### Scikit-learn Pipelines
```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=42))
])

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)
```

## Async Programming

### Modern Async/Await
```python
import asyncio
import aiohttp

async def fetch_url(session, url):
    """Fetch URL asynchronously."""
    async with session.get(url) as response:
        return await response.text()

async def fetch_multiple_urls(urls):
    """Fetch multiple URLs concurrently."""
    async with aiohttp.ClientSession() as session:
        tasks = [fetch_url(session, url) for url in urls]
        results = await asyncio.gather(*tasks)
        return results

# Run async code
urls = ['http://example.com', 'http://example.org']
results = asyncio.run(fetch_multiple_urls(urls))
```

## Security Best Practices

### 1. Environment Variables for Secrets
```python
import os
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv('API_KEY')
DATABASE_URL = os.getenv('DATABASE_URL')

# Never hardcode secrets
# API_KEY = "sk-12345..."  # DON'T DO THIS
```

### 2. Input Validation
```python
import re
from email_validator import validate_email

def validate_user_input(email, age):
    """Validate user input."""
    # Validate email
    try:
        valid = validate_email(email)
        email = valid.email
    except Exception:
        raise ValueError("Invalid email address")

    # Validate age
    if not isinstance(age, int) or age < 0 or age > 150:
        raise ValueError("Invalid age")

    return email, age
```

### 3. Use Secrets Module for Random Values
```python
import secrets

# For security-sensitive random values
token = secrets.token_urlsafe(32)
password = secrets.token_hex(16)

# NOT for security: random.random()
```

## Logging

### Proper Logging Setup
```python
import logging
from logging.handlers import RotatingFileHandler

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# File handler with rotation
handler = RotatingFileHandler(
    'app.log',
    maxBytes=10485760,  # 10MB
    backupCount=5
)
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
handler.setFormatter(formatter)
logger.addHandler(handler)

# Usage
logger.info("Application started")
logger.warning("Low memory warning")
logger.error("Failed to connect to database", exc_info=True)
```

## Virtual Environments & Dependencies

### Project Setup
```bash
# Create virtual environment
python -m venv venv

# Activate (Linux/Mac)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Freeze dependencies
pip freeze > requirements.txt
```

### Requirements Files
```text
# requirements.txt - pinned versions for production
numpy==1.24.3
pandas==2.0.1
scikit-learn==1.2.2

# requirements-dev.txt - development dependencies
pytest==7.3.1
black==23.3.0
flake8==6.0.0
mypy==1.3.0
```

## Common Anti-Patterns to Avoid

1. **Don't use `from module import *`** - Makes code unclear
2. **Avoid global variables** - Use function parameters and returns
3. **Don't ignore exceptions with bare `except: pass`**
4. **Avoid premature optimization** - Profile first
5. **Don't reinvent the wheel** - Use standard library and well-known packages
6. **Avoid deep nesting** - Extract functions, use early returns
7. **Don't mutate during iteration** - Create new collections
8. **Avoid string concatenation in loops** - Use `join()` or f-strings

## Tools & Linters

### Essential Tools
- **black**: Code formatter
- **flake8**: Style guide enforcement
- **pylint**: Code analysis
- **mypy**: Static type checker
- **pytest**: Testing framework
- **isort**: Import sorter
- **bandit**: Security linter

### Pre-commit Configuration
```yaml
# .pre-commit-config.yaml
repos:
  - repo: https://github.com/psf/black
    rev: 23.3.0
    hooks:
      - id: black
  - repo: https://github.com/PyCQA/flake8
    rev: 6.0.0
    hooks:
      - id: flake8
  - repo: https://github.com/PyCQA/isort
    rev: 5.12.0
    hooks:
      - id: isort
```

## Summary Checklist

- [ ] Follow PEP 8 style guide
- [ ] Use type hints for function signatures
- [ ] Write comprehensive docstrings
- [ ] Use context managers for resource handling
- [ ] Prefer list comprehensions for simple transformations
- [ ] Handle exceptions specifically, never use bare except
- [ ] Use f-strings for string formatting
- [ ] Leverage pathlib for file operations
- [ ] Use appropriate data structures (sets, defaultdict, etc.)
- [ ] Avoid mutable default arguments
- [ ] Write unit tests for all functions
- [ ] Use virtual environments
- [ ] Keep dependencies pinned in requirements.txt
- [ ] Set up logging properly
- [ ] Never commit secrets or credentials
- [ ] Profile before optimizing
- [ ] Use linters and formatters (black, flake8, mypy)
