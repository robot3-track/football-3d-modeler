import { NextResponse } from 'next/server';

type Point = { x: number; y: number };

const WORKFLOW_URL =
  'https://serverless.roboflow.com/yolo-soccer-data/workflows/soccer-vsoccer-3ezqd-qdvg3-1-yolo11n-t1-logic';

const ROUTE_VERSION = 'track-route-roboflow-fieldpositions-v4';

function unwrapRoboflowValue(value: any) {
  if (value && typeof value === 'object' && 'value' in value) return value.value;
  return value;
}

function normalizePolygon(poly: any): Point[] {
  if (!Array.isArray(poly)) return [];

  return poly
    .map((p) => {
      if (
        p &&
        typeof p === 'object' &&
        typeof p.x === 'number' &&
        typeof p.y === 'number'
      ) {
        return { x: p.x, y: p.y };
      }

      if (
        Array.isArray(p) &&
        typeof p[0] === 'number' &&
        typeof p[1] === 'number'
      ) {
        return { x: p[0], y: p[1] };
      }

      return null;
    })
    .filter(Boolean) as Point[];
}

function pointInPolygon(pt: Point, polygon: Point[]) {
  // No polygon means do not filter.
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

  // Roboflow detection format: x/y are center coordinates.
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

  // Alternate xyxy format.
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

  // Custom mapper style.
  if (Array.isArray(prediction.bbox_xyxy) && prediction.bbox_xyxy.length === 4) {
    const [minX, minY, maxX, maxY] = prediction.bbox_xyxy;
    if (
      typeof minX === 'number' &&
      typeof minY === 'number' &&
      typeof maxX === 'number' &&
      typeof maxY === 'number'
    ) {
      return { minX, minY, maxX, maxY };
    }
  }

  // Generic bbox array, assume [x, y, width, height] if present.
  if (Array.isArray(prediction.bbox) && prediction.bbox.length === 4) {
    const [x, y, width, height] = prediction.bbox;

    if (
      typeof x === 'number' &&
      typeof y === 'number' &&
      typeof width === 'number' &&
      typeof height === 'number'
    ) {
      return {
        minX: x,
        minY: y,
        maxX: x + width,
        maxY: y + height,
      };
    }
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
        // In HTTP polling mode, this is a per-frame detection id, not a persistent tracker id.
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

function extractWorkflowOutput(result: any) {
  if (Array.isArray(result?.outputs)) {
    return result.outputs[0] ?? {};
  }

  if (result?.outputs && typeof result.outputs === 'object') {
    return result.outputs;
  }

  if (Array.isArray(result)) {
    return result[0] ?? {};
  }

  if (result && typeof result === 'object') {
    return result;
  }

  return {};
}

function extractRawPredictions(output: any) {
  const rawPredictionObject =
    unwrapRoboflowValue(output.predictions) ??
    unwrapRoboflowValue(output.model_predictions) ??
    output.predictions ??
    output.model_predictions ??
    {};

  if (Array.isArray(rawPredictionObject?.predictions)) {
    return {
      rawPredictionObject,
      rawPredictions: rawPredictionObject.predictions,
    };
  }

  if (Array.isArray(rawPredictionObject)) {
    return {
      rawPredictionObject,
      rawPredictions: rawPredictionObject,
    };
  }

  return {
    rawPredictionObject,
    rawPredictions: [],
  };
}

function extractFrameSize(output: any, rawPredictionObject: any) {
  const fieldCalibration =
    unwrapRoboflowValue(output.field_calibration) ??
    unwrapRoboflowValue(output.fieldCalibration) ??
    null;

  const outputImage =
    output.output_image ??
    output.outputImage ??
    null;

  return {
    width:
      fieldCalibration?.frame_size?.width ??
      outputImage?.video_metadata?.width ??
      rawPredictionObject?.image?.width ??
      rawPredictionObject?.image?.dimensions?.width,
    height:
      fieldCalibration?.frame_size?.height ??
      outputImage?.video_metadata?.height ??
      rawPredictionObject?.image?.height ??
      rawPredictionObject?.image?.dimensions?.height,
  };
}

export async function POST(request: Request) {
  try {
    const { imageBase64, fieldPolygon } = await request.json();

    if (!process.env.ROBOFLOW_API_KEY) {
      return NextResponse.json(
        {
          success: false,
          routeVersion: ROUTE_VERSION,
          error: 'Missing ROBOFLOW_API_KEY in .env.local or Vercel environment variables',
        },
        { status: 500 }
      );
    }

    const cleanBase64 = String(imageBase64 || '').replace(
      /^data:image\/[a-zA-Z0-9.+-]+;base64,/,
      ''
    );

    if (!cleanBase64) {
      return NextResponse.json(
        {
          success: false,
          routeVersion: ROUTE_VERSION,
          error: 'Missing imageBase64',
        },
        { status: 400 }
      );
    }

    const normalizedFieldPolygon = normalizePolygon(fieldPolygon);

    const rfRes = await fetch(WORKFLOW_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
      },
      cache: 'no-store',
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

    let result: any = null;

    try {
      result = await rfRes.json();
    } catch {
      const text = await rfRes.text().catch(() => '');
      return NextResponse.json(
        {
          success: false,
          routeVersion: ROUTE_VERSION,
          error: 'Roboflow returned a non-JSON response',
          status: rfRes.status,
          responseText: text,
        },
        { status: 500 }
      );
    }

    if (!rfRes.ok) {
      return NextResponse.json(
        {
          success: false,
          routeVersion: ROUTE_VERSION,
          error: 'Roboflow Workflow request failed',
          workflowUrl: WORKFLOW_URL,
          details: result,
        },
        { status: rfRes.status }
      );
    }

    const output = extractWorkflowOutput(result);

    const workflowFieldPositions =
      unwrapRoboflowValue(output.field_positions) ??
      unwrapRoboflowValue(output.fieldPositions) ??
      [];

    const { rawPredictionObject, rawPredictions } = extractRawPredictions(output);
    const frameSize = extractFrameSize(output, rawPredictionObject);

    const fallbackFieldPositions = buildFieldPositionsFromRawPredictions(
      rawPredictions,
      normalizedFieldPolygon,
      frameSize
    );

    const fieldPositions =
      Array.isArray(workflowFieldPositions) && workflowFieldPositions.length > 0
        ? workflowFieldPositions
        : fallbackFieldPositions;

    const trackedPredictions =
      unwrapRoboflowValue(output.tracked_predictions) ??
      unwrapRoboflowValue(output.trackedPredictions) ??
      [];

    const fieldCalibration =
      unwrapRoboflowValue(output.field_calibration) ??
      unwrapRoboflowValue(output.fieldCalibration) ??
      {};

    return NextResponse.json({
      success: true,
      routeVersion: ROUTE_VERSION,
      workflowUrl: WORKFLOW_URL,

      fieldPositions,
      trackedPredictions,

      fieldCalibration: {
        ...fieldCalibration,
        route_fallback_used:
          Array.isArray(workflowFieldPositions) && workflowFieldPositions.length === 0,
        raw_predictions_count: rawPredictions.length,
        workflow_field_positions_count: Array.isArray(workflowFieldPositions)
          ? workflowFieldPositions.length
          : 0,
        fallback_field_positions_count: fallbackFieldPositions.length,
        field_positions_count: Array.isArray(fieldPositions) ? fieldPositions.length : 0,
        field_polygon_points: normalizedFieldPolygon.length,
        frame_size_from_route: frameSize,
      },

      raw: output,
    });
  } catch (error: unknown) {
    console.error('Internal Worker Error:', error);

    const message = error instanceof Error ? error.message : String(error);

    return NextResponse.json(
      {
        success: false,
        routeVersion: ROUTE_VERSION,
        error: message,
      },
      { status: 500 }
    );
  }
}
