// Create database and vector search index
db = db.getSiblingDB("company_rag");

// Create collection if it doesn't exist
db.createCollection("documents");

// Create vector search index with filter fields
db.documents.createSearchIndex({
  name: "vector_index",
  type: "vectorSearch",
  definition: {
    fields: [
      {
        type: "vector",
        path: "embedding",
        numDimensions: 1536,
        similarity: "cosine"
      },
      {
        type: "filter",
        path: "doc_type"
      },
      {
        type: "filter",
        path: "department"
      },
      {
        type: "filter",
        path: "has_code"
      },
      {
        type: "filter",
        path: "category"
      },
      {
        type: "filter",
        path: "subcategory"
      },
      {
        type: "filter",
        path: "keywords"
      }
    ]
  }
});

print("Vector search index with filters created successfully");

