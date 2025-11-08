"""
Test configuration and fixtures for the Document QA Chatbot tests.
"""

import pytest
import tempfile
import os
import shutil
from pathlib import Path


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_document_content():
    """Sample document content for testing."""
    return """
    Employee Handbook - Leave Policy
    
    1. Casual Leave
    Employees are entitled to twelve (12) casual leave days per calendar year.
    Six days can be used in the first half of the year (January-June) and 
    the other six in the second half (July-December).
    
    If an employee wishes to take six casual leave days at once, they must 
    request it at least 30 days in advance from their Supervisor/Head of 
    Department (HOD) or the HR department.
    
    2. Short Leave
    For unavoidable circumstances, an employee can request a short leave 
    through the MTBC Global Portal, which requires approval from their 
    Manager or the HR Department.
    
    Fixed-salary employees are allowed a maximum of one short leave per month.
    If an employee takes more than one short leave in a month, it will be 
    considered unpaid.
    
    3. Leave Approval Process
    An employee cannot take leave unless it is first confirmed by their 
    Manager and then receives final approval from the GM, COO, or HRM, 
    depending on the leave type.
    
    Normally, leave must be requested at least three days in advance and 
    have prior approval from a Supervisor.
    
    For leave lasting more than 6 days, the request must be made to the 
    respective manager at least one month in advance to avoid rejection.
    """


@pytest.fixture 
def sample_chat_messages():
    """Sample chat messages for testing."""
    return [
        {"role": "user", "content": "How many casual leave days do employees get?"},
        {"role": "user", "content": "What is the approval process for leave?"},
        {"role": "user", "content": "Can I take short leave every week?"}
    ]


@pytest.fixture
def mock_embeddings():
    """Mock embeddings for testing similarity search."""
    import numpy as np
    return {
        "query": np.array([0.9, 0.1, 0.0]),
        "similar": np.array([0.8, 0.2, 0.0]),
        "different": np.array([0.1, 0.1, 0.8])
    }