import { NextResponse } from 'next/server';

const WORKFLOW_URL =
  'https://serverless.roboflow.com/infer/workflows/yolo-soccer-data/soccer-vsoccer-3ezqd-qdvg3-1-yolo11n-t1-logic';

function unwrapRoboflowValue(value: any) {
  if (value && typeof value === 'object' && 'value' in value) return value.value;
  return value;
}

export async function POST(request: Request) {
  try {
    const { imageBase64, fieldPolygon } = await request.json();

    if (!process.env.ROBOFLOW_API_KEY) {
      return NextResponse.json(
        { success: false, error: 'Missing ROBOFLOW_API_KEY in .env.local' },
        { status: 500 }
      );
    }

    const cleanBase64 = String(imageBase64 || '').replace(
      /^data:image\/[a-zA-Z0-9.+-]+;base64,/,
      ''
    );

    if (!cleanBase64) {
      return NextResponse.json(
        { success: false, error: 'Missing imageBase64' },
        { status: 400 }
      );
    }

    const rfRes = await fetch(WORKFLOW_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        api_key: process.env.ROBOFLOW_API_KEY,
        inputs: {
          image: {
            type: 'base64',
            value: cleanBase64,
          },
          field_polygon: JSON.stringify(fieldPolygon ?? []),
        },
      }),
    });

    const result = await rfRes.json();

    if (!rfRes.ok) {
      return NextResponse.json(
        {
          success: false,
          error: 'Roboflow Workflow request failed',
          details: result,
        },
        { status: rfRes.status }
      );
    }

    const output = result?.outputs?.[0] ?? {};

    const fieldPositions =
      unwrapRoboflowValue(output.field_positions) ??
      unwrapRoboflowValue(output.fieldPositions) ??
      [];

    const trackedPredictions =
      unwrapRoboflowValue(output.tracked_predictions) ??
      unwrapRoboflowValue(output.predictions) ??
      [];

    const fieldCalibration =
      unwrapRoboflowValue(output.field_calibration) ??
      unwrapRoboflowValue(output.fieldCalibration) ??
      null;

    const outputImage = unwrapRoboflowValue(output.output_image) ?? null;

    return NextResponse.json({
      success: true,
      fieldPositions,
      trackedPredictions,
      fieldCalibration,
      outputImage,
      raw: output,
    });
  } catch (error: unknown) {
    console.error('Internal Worker Error:', error);
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}
