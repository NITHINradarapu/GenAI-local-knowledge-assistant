function cosineSimilarity(vectorA, vectorB) {
  if (vectorA.length !== vectorB.length) {
    throw new Error("Embedding vectors must have the same length.");
  }

  let dotProduct = 0;
  let magnitudeA = 0;
  let magnitudeB = 0;

  for (let i = 0; i < vectorA.length; i++) {
    dotProduct += vectorA[i] * vectorB[i];
    magnitudeA += vectorA[i] ** 2;
    magnitudeB += vectorB[i] ** 2;
  }

  const denominator = Math.sqrt(magnitudeA) * Math.sqrt(magnitudeB);
  return denominator === 0 ? 0 : dotProduct / denominator;
}

export async function retrieveChunks(index, question, embeddings, limit = 2) {
  const questionVector = await embeddings.embedQuery(
    `search_query: ${question}`
  );

  return index.chunks
    .map((text, chunkIndex) => ({
      text,
      index: chunkIndex,
      score: cosineSimilarity(questionVector, index.vectors[chunkIndex]),
    }))
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);
}