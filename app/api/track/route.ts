import { NextResponse } from 'next/server';

type Point = { x: number; y: number };

const WORKFLOW_URL =
  'https://serverless.roboflow.com/infer/workflows/yolo-soccer-data/soccer-vsoccer-3ezqd-qdvg3-1-yolo11n-t1-logic';

function unwrapRoboflowValue(value: any) {
  if (value && typeof value === 'object' && 'value' in value) return value.value;
  return value;
}

function normalizePolygon(poly: any): Point[] {
  if (!Array.isArray(poly)) return [];

  return poly
    .map((p) => {
      if (p && typeof p === 'object' && typeof p.x === 'number' && typeof p.y === 'number') {
        return { x: p.x, y: p.y };
      }

      if (Array.isArray(p) && typeof p[0] === 'number' && typeof p[1] === 'number') {
        return { x: p[0], y: p[1] };
      }

      return null;
    })
    .filter(Boolean) as Point[];
}

function pointInPolygon(pt: Point, polygon: Point[]) {
  if (polygon.length < 3) return true;

  const { x, y } = pt;
  let inside = false;

  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const xi = polygon[i].x;
    const yi = polygon[i].y;
    const xj = polygon[j].x;
    const yj = polygon[j].y;

    const intersects =
      yi > y !== yj > y &&
      x < ((xj - xi) * (y - yi)) / ((yj - yi) || 0.00001) + xi;

    if (intersects) inside = !inside;
  }

  return inside;
}

function boxFromPrediction(prediction: any) {
  if (!prediction || typeof prediction !== 'object') return null;

  if (
    typeof prediction.x === 'number' &&
    typeof prediction.y === 'number' &&
    typeof prediction.width === 'number' &&
    typeof prediction.height === 'number'
  ) {
    const minX = prediction.x - prediction.width / 2;
    const minY = prediction.y - prediction.height / 2;
    const maxX = prediction.x + prediction.width / 2;
    const maxY = prediction.y + prediction.height / 2;

    return { minX, minY, maxX, maxY };
  }

  if (
    typeof prediction.xmin === 'number' &&
    typeof prediction.ymin === 'number' &&
    typeof prediction.xmax === 'number' &&
    typeof prediction.ymax === 'number'
  ) {
    return {
      minX: prediction.xmin,
      minY: prediction.ymin,
      maxX: prediction.xmax,
      maxY: prediction.ymax,
    };
  }

  if (Array.isArray(prediction.bbox_xyxy) && prediction.bbox_xyxy.length === 4) {
    const [minX, minY, maxX, maxY] = prediction.bbox_xyxy;
    return { minX, minY, maxX, maxY };
  }

  return null;
}

function buildFieldPositionsFromRawPredictions(
  rawPredictions: any[],
  fieldPolygon: Point[],
  frameSize?: { width?: number; height?: number }
) {
  const width = Number(frameSize?.width ?? 0);
  const height = Number(frameSize?.height ?? 0);

  return rawPredictions
    .map((prediction, idx) => {
      const box = boxFromPrediction(prediction);
      if (!box) return null;

      const footX = (box.minX + box.maxX) / 2;
      const footY = box.maxY;

      if (!pointInPolygon({ x: footX, y: footY }, fieldPolygon)) {
        return null;
      }

      const className = String(
        prediction.class ??
          prediction.class_name ??
          prediction.label ??
          prediction.name ??
          ''
      );

      const confidence =
        typeof prediction.confidence === 'number'
          ? prediction.confidence
          : typeof prediction.score === 'number'
          ? prediction.score
          : 1;

      return {
        tracker_id: prediction.tracker_id ?? prediction.detection_id ?? idx,
        class_name: className,
        class_id: typeof prediction.class_id === 'number' ? prediction.class_id : -1,
        confidence,
        bbox_xyxy: [box.minX, box.minY, box.maxX, box.maxY],
        bbox_center_px: {
          x: (box.minX + box.maxX) / 2,
          y: (box.minY + box.maxY) / 2,
        },
        footpoint_px: {
          x: footX,
          y: footY,
        },
        footpoint_norm: {
          x: width ? footX / width : 0,
          y: height ? footY / height : 0,
        },
        frame_size: {
          width,
          height,
        },
        inside_field_polygon: true,
      };
    })
    .filter(Boolean);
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

    const normalizedFieldPolygon = normalizePolygon(fieldPolygon);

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
          field_polygon: JSON.stringify(normalizedFieldPolygon),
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

    const workflowFieldPositions =
      unwrapRoboflowValue(output.field_positions) ??
      unwrapRoboflowValue(output.fieldPositions) ??
      [];

    const rawPredictionObject =
      unwrapRoboflowValue(output.predictions) ??
      output.predictions ??
      {};

    const rawPredictions = Array.isArray(rawPredictionObject?.predictions)
      ? rawPredictionObject.predictions
      : Array.isArray(rawPredictionObject)
      ? rawPredictionObject
      : [];

    const frameSize = {
      width:
        output?.field_calibration?.frame_size?.width ??
        output?.output_image?.video_metadata?.width ??
        rawPredictionObject?.image?.width,
      height:
        output?.field_calibration?.frame_size?.height ??
        output?.output_image?.video_metadata?.height ??
        rawPredictionObject?.image?.height,
    };

    const fieldPositions =
      Array.isArray(workflowFieldPositions) && workflowFieldPositions.length > 0
        ? workflowFieldPositions
        : buildFieldPositionsFromRawPredictions(
            rawPredictions,
            normalizedFieldPolygon,
            frameSize
          );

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
      fieldCalibration: {
        ...fieldCalibration,
        route_fallback_used:
          Array.isArray(workflowFieldPositions) && workflowFieldPositions.length === 0,
        raw_predictions_count: rawPredictions.length,
        field_positions_count: Array.isArray(fieldPositions) ? fieldPositions.length : 0,
        field_polygon_points: normalizedFieldPolygon.length,
      },
      outputImage,
      raw: output,
    });
  } catch (error: unknown) {
    console.error('Internal Worker Error:', error);
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}
