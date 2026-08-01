

def test_chat_empty_question(test_client):
    """Test chat with empty question"""
    response = test_client.post("/chat", json={"question": ""})
    assert response.status_code == 422


def test_chat_missing_question(test_client):
    """Test chat with missing question field"""
    response = test_client.post("/chat", json={})
    assert response.status_code == 422


def test_chat_with_question(test_client):
    """Test chat endpoint accepts valid question"""
    response = test_client.post("/chat", json={"question": "What is this about?"})
    assert response.status_code == 200
    data = response.json()
    assert "answer" in data
    assert "sources" in data
    assert "provider_used" in data


def test_chat_stream_endpoint(test_client):
    """Test streaming chat endpoint"""
    response = test_client.post("/chat/stream", json={"question": "What is this about?"})
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/plain; charset=utf-8"
