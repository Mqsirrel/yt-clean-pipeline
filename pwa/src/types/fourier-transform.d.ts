declare module "fourier-transform" {
  export default function rfft(
    input: ArrayLike<number>,
    output?: Float64Array
  ): Float64Array;
  export function fft(
    input: ArrayLike<number>,
    output?: [Float64Array, Float64Array]
  ): [Float64Array, Float64Array];
  export function ifft(
    re: ArrayLike<number>,
    im: ArrayLike<number>,
    output?: Float64Array
  ): Float64Array;
}
