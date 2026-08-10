import { NextResponse } from 'next/server';
import { callRoboflowWorkflow, parseRoboflowWorkflowResponse } from '../../../lib/roboflow';

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const { imageBase64 } = body;

    if (!imageBase64 || typeof imageBase64 !== 'string') {
      return NextResponse.json({ success: false, error: 'Missing imageBase64 in request body.' }, { status: 400 });
    }

    const workflowResponse = await callRoboflowWorkflow(imageBase64);
    const predictions = parseRoboflowWorkflowResponse(workflowResponse);

    return NextResponse.json({ success: true, predictions });

  } catch (error: unknown) {
    console.error("Internal Worker Error:", error);
    const message = error instanceof Error ? error.message : String(error);
    return NextResponse.json({ success: false, error: message }, { status: 500 });
  }
}