export type RoboflowWorkflowResponse = {
  outputs?: Array<{ predictions?: unknown }>;
};

const WORKFLOW_URL =
  'https://serverless.roboflow.com/yolo-soccer-data/workflows/soccer-vsoccer-3ezqd-qdvg3-1-yolo11n-t1-logic';
const MAX_RETRIES = 3;
const REQUEST_TIMEOUT_MS = 12000;
const BACKOFF_BASE_MS = 500;

function stripDataUrl(value: string) {
  return value.replace(/^data:[^;]+;base64,/, '');
}

function delay(ms: number) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function buildRoboflowRequestPayload(base64Image: string, apiKey: string) {
  return {
    api_key: apiKey,
    inputs: {
      image: {
        type: 'base64',
        value: stripDataUrl(base64Image),
      },
    },
  };
}

export async function callRoboflowWorkflow(
  imageBase64: string,
  signal?: AbortSignal
): Promise<RoboflowWorkflowResponse> {
  const apiKey = process.env.ROBOFLOW_API_KEY;
  if (!apiKey) {
    throw new Error('Missing required environment variable ROBOFLOW_API_KEY');
  }

  let lastError: unknown;
  for (let attempt = 1; attempt <= MAX_RETRIES; attempt += 1) {
    const timeoutController = new AbortController();
    const timeout = setTimeout(() => timeoutController.abort(), REQUEST_TIMEOUT_MS);

    try {
      const response = await fetch(WORKFLOW_URL, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
        body: JSON.stringify(buildRoboflowRequestPayload(imageBase64, apiKey)),
        signal: signal ?? timeoutController.signal,
      });

      clearTimeout(timeout);
      const payload = await response.json();

      if (!response.ok) {
        const message = payload?.error ?? JSON.stringify(payload);
        throw new Error(`Roboflow workflow call failed (${response.status}): ${message}`);
      }

      return payload as RoboflowWorkflowResponse;
    } catch (error) {
      clearTimeout(timeout);
      lastError = error;
      const isLastAttempt = attempt === MAX_RETRIES;
      if (isLastAttempt) {
        throw new Error(
          `Roboflow workflow request failed after ${MAX_RETRIES} attempts: ${
            error instanceof Error ? error.message : String(error)
          }`
        );
      }
      await delay(BACKOFF_BASE_MS * attempt);
    }
  }

  throw new Error(`Roboflow workflow request failed: ${String(lastError)}`);
}

export function parseRoboflowWorkflowResponse(
  response: RoboflowWorkflowResponse
): unknown {
  const outputs = response?.outputs;
  const predictions =
    outputs?.[0]?.predictions ??
    (Array.isArray(outputs) ? outputs : undefined) ??
    (response as any).predictions;

  if (predictions === undefined || predictions === null) {
    throw new Error('Roboflow workflow response missing predictions');
  }

  return predictions;
}
