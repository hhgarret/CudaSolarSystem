/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#ifndef _SIMPLETEXTURE3D_KERNEL_CU_
#define _SIMPLETEXTURE3D_KERNEL_CU_

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include <helper_cuda.h>
#include <helper_math.h>


typedef unsigned int uint;
typedef unsigned char uchar;

cudaArray *d_volumeArray = 0;
cudaTextureObject_t tex;  // 3D texture




__global__ void d_render(uint *d_output, float4 *d_planets, uint imageW, uint imageH, float w , float3 cameraPos, float4 cameraDir, double cameraNearClipDist, double fov) {
  uint x = blockIdx.x*blockDim.x + threadIdx.x;
  uint y = blockIdx.y*blockDim.y + threadIdx.y;
  float deg2rad = 0.01745329251;
  float aspect = 1;
  float planeHeight = cameraNearClipDist * tan(fov * 0.5f * deg2rad) * 2;
  planeHeight = 1;
  float planeWidth = planeHeight * aspect;
  float3 bottomLeftLocal = make_float3( - planeWidth / 2, -planeHeight / 2, cameraNearClipDist);
  float u = x / (float)imageW;
  float v = y / (float)imageH;

  float3 pointLocal = make_float3(bottomLeftLocal.x + planeWidth * u, bottomLeftLocal.y + planeHeight * v, bottomLeftLocal.z);
  // point = camT.position + camT.right * pointLocal.x + camT.up*pointLocal.y + camT.forward*pointLocal.z
  float3 cameraForward = make_float3(2 * (cameraDir.x * cameraDir.z + cameraDir.w * cameraDir.y), 2 * (cameraDir.y * cameraDir.z - cameraDir.w * cameraDir.x), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.y * cameraDir.y));
  float3 cameraUp = make_float3(2 * (cameraDir.x * cameraDir.y - cameraDir.w * cameraDir.z), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.z * cameraDir.z), 2 * (cameraDir.y * cameraDir.z + cameraDir.w * cameraDir.x));
  float3 cameraRight = make_float3(-1 + 2 * (cameraDir.y * cameraDir.y + cameraDir.z * cameraDir.z), 2 * (cameraDir.x * cameraDir.y + cameraDir.w * cameraDir.z), 2 * (cameraDir.x * cameraDir.z - cameraDir.w * cameraDir.y));
  float3 point = cameraPos + cameraRight*pointLocal.x + cameraUp*pointLocal.y + cameraForward*pointLocal.z;
  // dir = (point-camT.position).normalized
  float3 dir = normalize(point + cameraPos * -1);
  // read from 3D texture
  float voxel = 0;
  float step = 0.5;
  float sphereWidth = 0.5;
  float totalLength = 100;
  float3 spherePos = make_float3(d_planets[0].x, d_planets[0].y, d_planets[0].z);
  for (float i = 0; i < totalLength; i += step) {
      float3 temp = spherePos - point;
      float dist = sqrt(dot(temp, temp));
      if (dist <= sphereWidth) {
          voxel = 255 - i;
          break;
      }
      point = point + dir*step;

  }
  
  if ((x < imageW) && (y < imageH)) {
    // write output color
    uint i = y*imageW + x;
    d_output[i] = voxel * (1 + 256 + 256*256);
  }
}


__global__ void d_renderGPU(uint* d_output, float4*d_planets, uint imageW, uint imageH, float w, float3 cameraPos, float4 cameraDir, double cameraNearClipDist, double fov) {
    uint x = blockIdx.x * blockDim.x + threadIdx.x;
    uint y = blockIdx.y * blockDim.y + threadIdx.y;

    float deg2rad = 0.01745329251;
    float aspect = 1;
    float planeHeight = cameraNearClipDist * tan(fov * 0.5f * deg2rad) * 2;
    planeHeight = 1;
    float planeWidth = planeHeight * aspect;
    float3 bottomLeftLocal = make_float3(-planeWidth / 2, -planeHeight / 2, cameraNearClipDist);
    float u = x / (float)imageW;
    float v = y / (float)imageH;


    float3 spherePos;

    float3 pointLocal = make_float3(bottomLeftLocal.x + planeWidth * u, bottomLeftLocal.y + planeHeight * v, bottomLeftLocal.z);
    float3 cameraForward = normalize(make_float3(2 * (cameraDir.x * cameraDir.z + cameraDir.w * cameraDir.y), 2 * (cameraDir.y * cameraDir.z - cameraDir.w * cameraDir.x), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.y * cameraDir.y)));
    float3 cameraUp = normalize(make_float3(2 * (cameraDir.x * cameraDir.y - cameraDir.w * cameraDir.z), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.z * cameraDir.z), 2 * (cameraDir.y * cameraDir.z + cameraDir.w * cameraDir.x)));
    float3 cameraRight = normalize(make_float3(-1 + 2 * (cameraDir.y * cameraDir.y + cameraDir.z * cameraDir.z), 2 * (cameraDir.x * cameraDir.y + cameraDir.w * cameraDir.z), 2 * (cameraDir.x * cameraDir.z - cameraDir.w * cameraDir.y)));
    


    float3 point = cameraPos + cameraRight * pointLocal.x + cameraUp * pointLocal.y + cameraForward * pointLocal.z;
    // dir = (point-camT.position).normalized
    float3 dir = normalize(point + cameraPos * -1);
    // read from 3D texture
    float voxel = 0;
    //float step = 0.5;
    float sphereWidth;
    float totalLength = 155;
    float i = 0;
    float intensity = 0;
    float distance = 255;
    float colors[6] = {257.0, 1.0, 1.0+256.0*256.0, 256.0, 256*256+256+1, 256.0 + 256.0*256.0};
    float3 S = make_float3(d_planets[0].x, d_planets[0].y, d_planets[0].z);
    int numplanets = 6;
        for(int i = 0; i < numplanets; i++){
            spherePos = make_float3(d_planets[i].x, d_planets[i].y, d_planets[i].z);
            sphereWidth = d_planets[i].w;
            float3 temp = spherePos - point;
            float discriminant = pow(dot(dir, point - spherePos), 2) - (dot(point - spherePos, point - spherePos) - pow(sphereWidth, 2));
            if (discriminant >= 0) {
                float tempdistance = -(dot(dir, point - spherePos)) - sqrt(discriminant); //min of +/- sqrt discrim?
                if (tempdistance > 0) {
                    if (tempdistance < distance) {
                        distance = tempdistance;
                        intensity = 256 - 10 * distance;
                        float3 Q = point + dir * distance;
                        float3 C = make_float3(d_planets[i].x, d_planets[i].y, d_planets[i].z);
                        float3 CtoQ = Q - C;
                        float3 CtoS = S - C;

                        float blocked = 1;
                        if (dot(CtoQ, CtoS) < 0 && i > 0) { //if it is even the right half of the planet to see the run
                            intensity = intensity / 2;
                        }
                        else {
                            //if no other planet is blocking the path to the sun
                            blocked = 1;
                            for (int j = 1; j < i; j++) { //look at each other planet, i.e., j != 0 or i, < i since only those planets can be between planet and sun
                                if (i == 0) { //original ray hit the sun
                                    blocked = 1;
                                    break;
                                }
                                //repeat ray tracing, but with Q and with QtoS on not planets[i] & planets[0]
                                //project a parallel beam to the sun from Q? i.e., CtoS + Q?
                                float3 spherePos2 = make_float3(d_planets[j].x, d_planets[j].y, d_planets[j].z);
                                float sphereWidth2 = d_planets[j].w;
                                float3 temp2 = spherePos2 - Q;
                                    float3 QtoS = normalize(S - C); //CtoS + Qs relative position to C
                                    float discriminant2 = pow(dot(QtoS, Q - spherePos2), 2) - (dot(Q - spherePos2, Q - spherePos2) - pow(sphereWidth2, 2));
                                    if (discriminant2 > 0) { //a solution, light is blocked on this path
                                        float tempdistance2 = -(dot(QtoS, Q - spherePos2)) - sqrt(discriminant2);
                                        //if(tempdistance2 < sqrt(dot(QtoS, QtoS))) //if the blocking part is between the sun and planet
                                        if(dot(S-C, S-make_float3(d_planets[j].x, d_planets[j].y, d_planets[j].z)) > 0) //if the planets are on the same side of the sun
                                        blocked = 1.5;
                                    }
                                    else { //there exists a path to light!
                                    }
                                }                            
                        }

                        voxel = ((int)(intensity / blocked)) * colors[i];
                        if (i == 3 && abs((Q - C).y) >= 0.25) {
                            voxel = ((int)(intensity/ blocked)) * colors[4];
                        }
                    }
            }
        }
}

    

    if ((x < imageW) && (y < imageH)) {
        // write output color
        uint i = y * imageW + x;
        d_output[i] = voxel;
    }
}

__global__ void d_render3helper(uint* d_output, uint y, float *h_output) {

    uint tx = blockIdx.x * blockDim.x + threadIdx.x;
    uint ty = blockIdx.y * blockDim.y + threadIdx.y;
    uint ti = ty*(blockDim.x*gridDim.x) + tx;
    d_output[y*512 + ti] = h_output[ti];
}

extern "C" void d_renderCPU(uint * d_output, float4 * d_planets, uint imageW, uint imageH, float w, float3 cameraPos, float4 cameraDir, double cameraNearClipDist, double fov, float* dh_output) {
    float deg2rad = 0.01745329251;
    float aspect = 1;
    float planeHeight = cameraNearClipDist * tan(fov * 0.5f * deg2rad) * 2;
    planeHeight = 1;
    float planeWidth = planeHeight * aspect;
    float3 bottomLeftLocal = make_float3(-planeWidth / 2, -planeHeight / 2, cameraNearClipDist); float3 cameraForward = normalize(make_float3(2 * (cameraDir.x * cameraDir.z + cameraDir.w * cameraDir.y), 2 * (cameraDir.y * cameraDir.z - cameraDir.w * cameraDir.x), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.y * cameraDir.y)));
    float3 cameraUp = normalize(make_float3(2 * (cameraDir.x * cameraDir.y - cameraDir.w * cameraDir.z), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.z * cameraDir.z), 2 * (cameraDir.y * cameraDir.z + cameraDir.w * cameraDir.x)));
    float3 cameraRight = normalize(make_float3(-1 + 2 * (cameraDir.y * cameraDir.y + cameraDir.z * cameraDir.z), 2 * (cameraDir.x * cameraDir.y + cameraDir.w * cameraDir.z), 2 * (cameraDir.x * cameraDir.z - cameraDir.w * cameraDir.y)));

    float colors[6] = { 257.0, 1.0, 1.0 + 256.0 * 256.0, 256.0, 256 * 256 + 256 + 1, 256.0 + 256.0 * 256.0 };

    float3 S = make_float3(d_planets[0].x, d_planets[0].y, d_planets[0].z); // S is the center of the solar system / sun
    int numplanets = 6;
    float h_output[512];

    //cv::Mat img = cv::imread("2k_earth_daymap.jpg");
    //unsigned char* d_input;
    //cudaMalloc(&d_input, img.rows * img.cols * 3);



    //float* dh_output = NULL;
    for (uint y = 0; y < imageH; y++) {
        for (uint x = 0; x < imageW; x++) {

            float u = x / (float)imageW;
            float v = y / (float)imageH;


            float3 spherePos;

            float3 pointLocal = make_float3(bottomLeftLocal.x + planeWidth * u, bottomLeftLocal.y + planeHeight * v, bottomLeftLocal.z);
            // point = camT.position + camT.right * pointLocal.x + camT.up*pointLocal.y + camT.forward*pointLocal.z
            float3 cameraForward = make_float3(2 * (cameraDir.x * cameraDir.z + cameraDir.w * cameraDir.y), 2 * (cameraDir.y * cameraDir.z - cameraDir.w * cameraDir.x), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.y * cameraDir.y));
            float3 cameraUp = make_float3(2 * (cameraDir.x * cameraDir.y - cameraDir.w * cameraDir.z), 1 - 2 * (cameraDir.x * cameraDir.x + cameraDir.z * cameraDir.z), 2 * (cameraDir.y * cameraDir.z + cameraDir.w * cameraDir.x));
            float3 cameraRight = make_float3(-1 + 2 * (cameraDir.y * cameraDir.y + cameraDir.z * cameraDir.z), 2 * (cameraDir.x * cameraDir.y + cameraDir.w * cameraDir.z), 2 * (cameraDir.x * cameraDir.z - cameraDir.w * cameraDir.y));


            float3 point = cameraPos + cameraRight * pointLocal.x + cameraUp * pointLocal.y + cameraForward * pointLocal.z;
            // dir = (point-camT.position).normalized
            float3 dir = normalize(point + cameraPos * -1);
            // read from 3D texture
            float voxel = 0;
            //float step = 0.5;
            float sphereWidth;
            float totalLength = 155;
            float i = 0;
            float intensity = 0;
            float distance = 255;
            for (int i = 0; i < numplanets; i++) { //find the planet that intersects with the current ray
                spherePos = make_float3(d_planets[i].x, d_planets[i].y, d_planets[i].z);
                sphereWidth = d_planets[i].w;
                float3 temp = spherePos - point;
                float discriminant = pow(dot(dir, point - spherePos), 2) - (dot(point - spherePos, point - spherePos) - pow(sphereWidth, 2));
                if (discriminant >= 0) { //there is a planet that intersects with the current ray
                    float tempdistance = -(dot(dir, point - spherePos)) - sqrt(discriminant); //min of +/- sqrt discrim?
                    if (tempdistance > 0) {
                        if (tempdistance < distance) { //only consider the closest planet found so far
                            distance = tempdistance;
                            intensity = 256 - 10 * distance;
                            float3 Q = point + dir * distance; // Q is the point of intersection with the ray and sphere
                            float3 C = make_float3(d_planets[i].x, d_planets[i].y, d_planets[i].z); // C is the center of the sphere
                            float3 CtoQ = Q - C; // the vector from the center of the current planet to the intersection
                            float3 CtoS = S - C; // the vector from the center of the current planet to the sun

                            float blocked = 1;
                            if (dot(CtoQ, CtoS) < 0 && i > 0) { //if it is even the right half of the planet to see the run
                                intensity = intensity / 2;
                            }
                            else {
                                //if no other planet is blocking the path to the sun
                                blocked = 1;
                                for (int j = 1; j < i; j++) { //look at each other planet, i.e., j != 0 or i, < i since only those planets can be between planet and sun
                                    if (i == 0) { //original ray hit the sun
                                        blocked = 1;
                                        break;
                                    }
                                    //repeat ray tracing, but with Q and with QtoS on not planets[i] & planets[0]
                                    //project a parallel beam to the sun from Q? i.e., CtoS + Q?
                                    float3 spherePos2 = make_float3(d_planets[j].x, d_planets[j].y, d_planets[j].z);
                                    float sphereWidth2 = d_planets[j].w;
                                    float3 temp2 = spherePos2 - Q;
                                    float3 QtoS = normalize(S - C); //CtoS + Qs relative position to C
                                    float discriminant2 = pow(dot(QtoS, Q - spherePos2), 2) - (dot(Q - spherePos2, Q - spherePos2) - pow(sphereWidth2, 2));
                                    if (discriminant2 > 0) { //a solution, light is blocked on this path
                                        float tempdistance2 = -(dot(QtoS, Q - spherePos2)) - sqrt(discriminant2);
                                        //if(tempdistance2 < sqrt(dot(QtoS, QtoS))) //if the blocking part is between the sun and planet
                                        if (dot(S - C, S - make_float3(d_planets[j].x, d_planets[j].y, d_planets[j].z)) > 0) //if the planets are on the same side of the sun
                                            blocked = 1.5;
                                    }
                                    else { //there exists a path to light!
                                    }
                                }
                            }

                            voxel = ((int)(intensity / blocked)) * colors[i];
                            if (i == 3 && abs((Q - C).y) >= 0.375) { // color in the snowy poles for the 3rd planet
                                voxel = ((int)(intensity / blocked)) * colors[4];
                            }
                            if (i == 4) { // lets use a equirectangular projection for the 4th planet in the solar system
                                float mag_r = sqrt(CtoQ.x *CtoQ.x + CtoQ.y *CtoQ.y + CtoQ.z *CtoQ.z); //use CtoQ to normalize the measurement onto a unit sphere
                                float azimuth = atan2(CtoQ.y, CtoQ.x); //this should go from -pi to pi
                                float incl = acos(CtoQ.z / mag_r); //this should go from 0 to pi

                                // reference image is 2048x1024
                                float pi = 3.1415926;
                                int img_u = (int)2048 * (azimuth + pi) / (2 * pi);
                                int img_v = (int)1024 * (incl / pi);
                            }
                        }
                    }
                }
            }



            if ((x < imageW) && (y < imageH)) {
                // write output color
                uint i = y * imageW + x;
                h_output[x] = voxel;
                if (x == imageW-1) {
                    int gridSize = 16;
                    int blockSize = 32;
                    cudaMemcpy(dh_output, h_output, sizeof(float) * 512, cudaMemcpyHostToDevice);
                    d_render3helper<<<gridSize, blockSize>>>(d_output, y, dh_output);
                }
            }
        }
    }
}

extern "C" void initCuda(const uchar *h_volume, cudaExtent volumeSize) {
  // create 3D array
  cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc<uchar>();
  checkCudaErrors(cudaMalloc3DArray(&d_volumeArray, &channelDesc, volumeSize));

  // copy data to 3D array
  cudaMemcpy3DParms copyParams = {0};
  copyParams.srcPtr =
      make_cudaPitchedPtr((void *)h_volume, volumeSize.width * sizeof(uchar),
                          volumeSize.width, volumeSize.height);
  copyParams.dstArray = d_volumeArray;
  copyParams.extent = volumeSize;
  copyParams.kind = cudaMemcpyHostToDevice;
  checkCudaErrors(cudaMemcpy3D(&copyParams));

}

extern "C" void render_kernel(dim3 gridSize, dim3 blockSize, uint *d_output, float4 *d_planets,
                              uint imageW, uint imageH, float w, float3 cameraPos, float4 cameraDir, double cameraNearClipDist, double fov, float4 *planets, float* dh_output, bool gpumode) {
    if (gpumode) {
        d_renderGPU<<<gridSize, blockSize>>>(d_output, d_planets, imageW, imageH, w, cameraPos, cameraDir,  cameraNearClipDist, fov);
    }
    else {
        d_renderCPU(d_output, planets, imageW, imageH, w, cameraPos, cameraDir, cameraNearClipDist, fov, dh_output);
    }
}
void cleanupCuda() {
  if (d_volumeArray) {
    checkCudaErrors(cudaFreeArray(d_volumeArray));
  }
}

#endif  // #ifndef _SIMPLETEXTURE3D_KERNEL_CU_
