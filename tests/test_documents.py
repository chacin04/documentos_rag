


def test_upload_no_file(test_client):
    """Test upload endpoint with no file"""
    response = test_client.post("/documents/upload")
    assert response.status_code == 422


def test_upload_invalid_file_type(test_client):
    """Test upload with unsupported file type"""
    response = test_client.post(
        "/documents/upload",
        files={"file": ("test.csv", b"content", "text/csv")},
    )
    assert response.status_code == 400


def test_list_documents(test_client):
    """Test listing documents"""
    response = test_client.get("/documents")
    assert response.status_code == 200
    data = response.json()
    assert "documents" in data
    assert "total" in data


def test_delete_nonexistent_document(test_client):
    """Test deleting a document that doesn't exist"""
    response = test_client.delete("/documents/nonexistent_doc")
    assert response.status_code == 404
