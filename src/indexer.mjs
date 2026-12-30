import { createHash } from "node:crypto";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import {
  CACHE_PATH,
  CHUNK_OVERLAP,
  CHUNK_SIZE,
  EMBEDDING_MODEL,
} from "./config.mjs";

function createCacheKey(documentText) {
  const input = JSON.stringify({
    documentText,
    embeddingModel: EMBEDDING_MODEL,
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
    documentPrefix: "search_document: ",
  });

  return createHash("sha256").update(input).digest("hex");
}

export async function loadOrCreateIndex(documentText, embeddings) {
  const cacheKey = createCacheKey(documentText);

  try {
    const savedText = await readFile(CACHE_PATH, "utf8");
    const savedIndex = JSON.parse(savedText);

    if (
      savedIndex.cacheKey === cacheKey &&
      Array.isArray(savedIndex.chunks) &&
      Array.isArray(savedIndex.vectors) &&
      savedIndex.chunks.length === savedIndex.vectors.length
    ) {
      console.log("Loaded document embeddings from cache.");
      return savedIndex;
    }

    console.log("Document or settings changed. Rebuilding embeddings...");
  } catch (error) {
    if (error.code === "ENOENT") {
      console.log("No cache found. Creating embeddings...");
    } else if (error instanceof SyntaxError) {
      console.log("Cache is not valid JSON. Rebuilding embeddings...");
    } else {
      throw error;
    }
  }

  const splitter = new RecursiveCharacterTextSplitter({
    chunkSize: CHUNK_SIZE,
    chunkOverlap: CHUNK_OVERLAP,
  });

  const chunks = await splitter.splitText(documentText);

  if (chunks.length === 0) {
    throw new Error("The document contains no text.");
  }

  const vectors = await embeddings.embedDocuments(
    chunks.map((chunk) => `search_document: ${chunk}`)
  );

  const index = { cacheKey, chunks, vectors };

  await mkdir(dirname(CACHE_PATH), { recursive: true });
  await writeFile(CACHE_PATH, JSON.stringify(index, null, 2), "utf8");

  console.log(`Saved ${chunks.length} chunks and their embeddings.`);
  return index;
}