// MongoDB initialization script for SiddhaVerse AI
// Automatically executed by the mongo:7 Docker image on first startup.

db = db.getSiblingDB("siddha_db");

if (!db.getCollectionNames().includes("translations")) {
  db.createCollection("translations", {
    validator: {
      $jsonSchema: {
        bsonType: "object",
        required: ["verse", "tamil", "english", "raw", "model_name", "created_at"],
        properties: {
          verse: {
            bsonType: "string",
            description: "Original classical Tamil Siddha verse",
          },
          tamil: {
            bsonType: "string",
            description: "Generated modern Tamil meaning",
          },
          english: {
            bsonType: "string",
            description: "Generated English meaning",
          },
          raw: {
            bsonType: "string",
            description: "Raw decoded output from the language model",
          },
          model_name: {
            bsonType: "string",
            description: "Base model name used for translation",
          },
          adapter_path: {
            bsonType: ["string", "null"],
            description: "LoRA adapter directory used for translation",
          },
          latency_ms: {
            bsonType: ["int", "double", "null"],
            description: "Inference duration in milliseconds",
          },
          created_at: {
            bsonType: "date",
            description: "UTC timestamp when the translation was saved",
          },
        },
      },
    },
    validationLevel: "moderate",
  });
}

db.translations.createIndex({ created_at: -1 }, { name: "idx_created_at_desc" });
db.translations.createIndex(
  { verse: "text", tamil: "text", english: "text" },
  { name: "idx_translations_text" }
);

print("Initialized siddha_db.translations collection and indexes.");
