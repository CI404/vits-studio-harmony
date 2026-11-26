/**
 * libortms.so - VITS ONNX Runtime NDK bridge (ONNX Runtime for OHOS 1.16.3).
 *
 * Same surface as libvitsms.so so the ArkTS side can pick an engine per model.
 * Inference runs on a dedicated pthread; the JS thread only awaits a Promise.
 */

export interface OrtInitResult {
  ok: boolean;
  threadNum: number;
  abi: string;
  lib: string;
  engine: string;
  version: string;
  msg?: string;
}

export interface OrtTensorInfo {
  name: string;
  dtype: string;
  dtypeId: number;
  /** -1 marks a dynamic ONNX axis: pass `shape` in the feed for it. */
  shape: number[];
  shapeText: string;
  elements: number;
  bytes: number;
}

export interface OrtLoadResult {
  ok: boolean;
  modelId?: number;
  loadMs: number;
  path?: string;
  inputs?: OrtTensorInfo[];
  outputs?: OrtTensorInfo[];
  msg?: string;
}

export interface OrtFeedItem {
  name?: string;
  shape?: number[];
  dtype?: string;
  data?: Float32Array | Int32Array | Float64Array | Uint8Array | ArrayBuffer;
  fill?: number;
}

export interface OrtOutStat {
  name: string;
  dtype: string;
  elements: number;
  bytes: number;
  min: number;
  max: number;
  mean: number;
  absMax: number;
  shape: number[];
  shapeText: string;
  first: number[];
  data?: Float32Array;
}

export interface OrtRunResult {
  ok: boolean;
  modelId: number;
  predictMs: number;
  threadPid: string;
  msg: string;
  outputs: OrtOutStat[];
}

export interface OrtDestroyResult {
  ok: boolean;
  destroyed: number;
}

export const init: (context?: Object, threadNum?: number) => OrtInitResult;
export const loadModel: (path: string) => OrtLoadResult;
export const run: (modelId: number, feed: OrtFeedItem[], returnData?: boolean) => Promise<OrtRunResult>;
export const destroy: (modelId?: number) => OrtDestroyResult;
export const version: () => string;
