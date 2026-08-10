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

  } catch (error: any) {
    console.error("Internal Worker Error Stack:", error.message);
    return NextResponse.json({ success: false, error: error.message }, { status: 500 });
  }
}