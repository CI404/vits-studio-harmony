/**
 * libvitsms.so - VITS MindSpore Lite NDK bridge.
 * Native inference runs on a dedicated pthread, so the ArkTS (JS) thread never blocks.
 */

export interface InitResult {
  ok: boolean;
  threadNum: number;
  affinityMode: number;
  abi: string;
  lib: string;
}

export interface TensorInfo {
  name: string;
  dtype: string;
  dtypeId: number;
  shape: number[];
  shapeText: string;
  elements: number;
  bytes: number;
}

export interface LoadResult {
  ok: boolean;
  modelId?: number;
  loadMs: number;
  path?: string;
  inputs?: TensorInfo[];
  outputs?: TensorInfo[];
  msg?: string;
}

export interface FeedItem {
  name?: string;
  shape?: number[];
  dtype?: string;
  data?: Float32Array | Int32Array | Float64Array | ArrayBuffer;
  fill?: number;
}

export interface OutStat {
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

export interface RunResult {
  ok: boolean;
  modelId: number;
  predictMs: number;
  threadPid: string;
  msg: string;
  outputs: OutStat[];
}

export interface DestroyResult {
  ok: boolean;
  destroyed: number;
}

export const init: (context?: Object, threadNum?: number, affinityMode?: number) => InitResult;
export const loadModel: (path: string) => LoadResult;
export const run: (modelId: number, feed: FeedItem[], returnData?: boolean) => Promise<RunResult>;
export const destroy: (modelId?: number) => DestroyResult;
export const version: () => string;
