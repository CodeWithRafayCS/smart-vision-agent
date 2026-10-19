/**
 * TypeScript contract and helper for querying the FastAPI backend.
 * In Phase 1, only GET /health is used to verify backend connectivity.
 */

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
  object_model_ready: boolean;
  allow_cloud_vision: boolean;
}

const API_BASE_URL = "http://localhost:8000";

export async function fetchBackendHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/health`, {
    method: "GET",
  });
  if (!response.ok) {
    throw new Error(`Backend returned HTTP ${response.status}`);
  }
  return (await response.json()) as HealthResponse;
}
