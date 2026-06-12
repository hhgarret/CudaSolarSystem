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

/*
  3D texture sample

  This sample loads a 3D volume from disk and displays slices through it
  using 3D texture lookups.
*/

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <helper_gl.h>
#include <time.h>

#if defined(__APPLE__) || defined(MACOSX)
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <GLUT/glut.h>
#ifndef glutCloseFunc
#define glutCloseFunc glutWMCloseFunc
#endif
#else
#include <GL/freeglut.h>
#endif

// includes, cuda
#include <vector_types.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

// CUDA utilities and system includes
#include <helper_cuda.h>
#include <helper_functions.h>
#include <vector_types.h>
#include <helper_math.h>

//#include <C:/Users/Harley/vcpkg_dir/vcpkg/installed/x64-windows/include/jpeglib.h>
//#include <C:/Users/Harley/vcpkg_dir/vcpkg/installed/x64-windows/include/jerror.h>
//#include <opencv2/opencv.hpp>
//#include <jpeglib.h>

typedef unsigned int uint;
typedef unsigned char uchar;

#define MAX_EPSILON_ERROR 5.0f
#define THRESHOLD 0.15f

const char *sSDKsample = "simpleTexture3D";

const char *volumeFilename = "Bucky.raw";
const cudaExtent volumeSize = make_cudaExtent(32, 32, 32);

const uint width = 512, height = 512;
const dim3 blockSize(16, 16, 1);
const dim3 gridSize(width / blockSize.x, height / blockSize.y);

float rotx = 0.0;  //user input variables
float roty = 0.0;
float rotz = 0.0;
float x = 0.0;
float y = 0.0;
float z = 0.0;

float t = 0.0;

int numofplanets = 6;
float4* planets; //xyz center of planet + radius of planet in w
float4* d_planets = NULL;
float* dh_output = NULL; //used for cpu to transfer output to d_output

GLuint pbo;  // OpenGL pixel buffer object
struct cudaGraphicsResource
    *cuda_pbo_resource;  // CUDA Graphics Resource (to transfer PBO)

bool linearFiltering = true;
bool animate = true;

StopWatchInterface *timer = NULL;
clock_t start, end;
double cpu_time_used;

uint *d_output = NULL;

// Auto-Verification Code
const int frameCheckNumber = 4;
int fpsCount = 0;  // FPS count for averaging
int fpsLimit = 1;  // FPS limit for sampling
int g_Index = 0;
unsigned int frameCount = 0;
unsigned int g_TotalErrors = 0;
volatile int g_GraphicsMapFlag = 0;
float4 rotateDir;

float4 cameraDir = make_float4(0.0, 0.0, 0.0, 1.0);
float3 cameraPos;

int *pArgc = NULL;
char **pArgv = NULL;

bool gpumode = true;

#ifndef MAX
#define MAX(a, b) ((a > b) ? a : b)
#endif

extern "C" void cleanup();
extern "C" void initCuda(const uchar *h_volume, cudaExtent volumeSize);
extern "C" void render_kernel(dim3 gridSize, dim3 blockSize, uint *d_output, float4 *d_planets,
                              uint imageW, uint imageH, float w, float3 cameraPos, float4 cameraDir, double cameraNearClipDist, float fov, float4 *planets, float* dh_output, bool gpumode);
extern void cleanupCuda();


void loadVolumeData(char *exec_path);

void computeFPS() {
  frameCount++;
  fpsCount++;

  cpu_time_used = ((double)(end - start)) / CLOCKS_PER_SEC;
  //printf("%f\n", cpu_time_used);

  char fps[256];
  sprintf(fps, "%s: %3.1f fps", sSDKsample, 1.f/cpu_time_used);
  glutSetWindowTitle(fps);

  /*if (fpsCount == fpsLimit) {
    float ifps = 1.f / (sdkGetAverageTimerValue(&timer) / 1000.f);
    fpsCount = 0;

    fpsLimit = ftoi(MAX(1.0f, ifps));
    sdkResetTimer(&timer);
  }*/
}

// render image using CUDA
float4 quatfromaxisangle(float x, float y, float z, float a) {
    float factor = sin(a / 2.0);
    float xx = x * factor;
    float yy = y * factor;
    float zz = z * factor;
    float w = cos(a / 2.0);
    

    return normalize(make_float4(xx, yy, zz, w));
}
float4 quatfromeulerangle(float x, float y, float z, float a) {
    float yaw = x*3.1415/180;
    float pitch = y*3.1415/180;
    float roll = z*3.1415/180;
    float xx = sin(roll / 2) * cos(pitch / 2) * cos(yaw / 2) - cos(roll / 2) * sin(pitch / 2) * sin(yaw / 2);
    float yy = cos(roll / 2) * sin(pitch / 2) * cos(yaw / 2) + sin(roll / 2) * cos(pitch / 2) * sin(yaw / 2);
    float zz = cos(roll / 2) * cos(pitch / 2) * cos(yaw / 2) + sin(roll / 2) * sin(pitch / 2) * sin(yaw / 2);
    float w = cos(roll / 2) * cos(pitch / 2) * cos(yaw / 2) + sin(roll / 2) * sin(pitch / 2) * sin(yaw / 2);

    return normalize(make_float4(xx, yy, zz, w));
}

float4 multiplyquats(float4 a, float4 b) {
    float w = a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z;
    float i = a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y;
    float j = a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x;
    float k = a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w;
    return normalize(make_float4(i, j, k, w));
}

void render() {
  // map PBO to get CUDA device pointer
  g_GraphicsMapFlag++;
  checkCudaErrors(cudaGraphicsMapResources(1, &cuda_pbo_resource, 0));
  size_t num_bytes;
  checkCudaErrors(cudaGraphicsResourceGetMappedPointer(
      (void **)&d_output, &num_bytes, cuda_pbo_resource));
  // printf("CUDA mapped PBO: May access %ld bytes\n", num_bytes);

  // call CUDA kernel, writing results to PBO

  for (int i = 1; i < numofplanets; i++) {
      //planets[i] = make_float4(i*sin(i), 5, i*cos(i), (i * 1.0 / 10.0) + 0.1);
      int freq = pow((numofplanets + 1 - i), 2);
      planets[i] = make_float4(i * cos(t * freq * 3.1415 / 180), 5, i * sin(t * freq * 3.1415 / 180), (i * 1.0 / 10.0));
  }

  checkCudaErrors(cudaMemcpy(d_planets, planets, sizeof(float4) * numofplanets, cudaMemcpyHostToDevice));


  cameraPos = make_float3(0.0+x, 5.0+y, -4.0+z);
  
  double cameraNearClipDist = 0.5;
  double fov = (90);
  float w = 0.0f;
  render_kernel(gridSize, blockSize, d_output, d_planets, width, height, w, cameraPos, cameraDir, cameraNearClipDist, fov, planets, dh_output, gpumode);
  getLastCudaError("render_kernel failed");

  if (g_GraphicsMapFlag) {
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));
    g_GraphicsMapFlag--;
  }
}

// display results using OpenGL (called by GLUT)
void display() {
  sdkStartTimer(&timer);
  start = clock();

  render();

  // display results
  glClear(GL_COLOR_BUFFER_BIT);

  // draw image from PBO
  glDisable(GL_DEPTH_TEST);
  glRasterPos2i(0, 0);
  glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
  glDrawPixels(width, height, GL_RGBA, GL_UNSIGNED_BYTE, 0);
  glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

  glutSwapBuffers();
  glutReportErrors();

  sdkStopTimer(&timer);
  end = clock();
  computeFPS();
}

void idle() {
   //rotx = 0.0f;
   //roty = 0.0f;
   //rotz = 0.0f;
  if (animate) {
    //w += 0.01f;
      t += .05f;
    glutPostRedisplay();
  }
}

void keyboard(unsigned char key, int a, int b) {
    float move = 0.05f;
    float rotate = 5;
  switch (key) {
    case 27:
#if defined(__APPLE__) || defined(MACOSX)
      exit(EXIT_SUCCESS);
      glutDestroyWindow(glutGetWindow());
      return;
#else
      glutDestroyWindow(glutGetWindow());
      return;
#endif

    case 'w':
        z += move;
        break;
    case 's':
        z -= move;
        break;
    case 'd':
        x -= move;
        break;
    case 'a':
        x += move;
        break;
    case 'e':
        y += move;
        break;
    case 'q':
        y -= move;
        break;
    case 'i':
      //rotx -= 0.5f;
      //rotx = -1;

        rotateDir = quatfromaxisangle(1, 0, 0, rotate *3.1415/180);
        cameraDir = multiplyquats(cameraDir, rotateDir);
      break;

    case 'k':
      //rotx += 0.5f;
      //rotx = 1;
        rotateDir = quatfromaxisangle(1, 0, 0, -rotate * 3.1415 / 180);
        cameraDir = multiplyquats(cameraDir, rotateDir);
      break;
    case 'j':
        //roty += 0.5f;
        //roty = 1;
        rotateDir = quatfromaxisangle(0, 1, 0, rotate * 3.1415 / 180);
        cameraDir = multiplyquats(cameraDir, rotateDir);
        break;
    case 'l':
        //roty -= 0.5f;
        //roty = -1;
        rotateDir = quatfromaxisangle(0, 1, 0, -rotate * 3.1415 / 180);
        cameraDir = multiplyquats(cameraDir, rotateDir);
        break;
    case 'u':
        //rotz += 0.5f;
        //rotz = 1;
        rotateDir = quatfromaxisangle(0, 0, 1, rotate * 3.1415 / 180);
        cameraDir = multiplyquats(cameraDir, rotateDir);
        break;
    case 'o':
        //rotz -= 0.5f;
        //rotz = -1;
        rotateDir = quatfromaxisangle(0, 0, 1, -rotate * 3.1415 / 180);
        cameraDir = multiplyquats(cameraDir, rotateDir);
        break;
    case 'f':
      linearFiltering = !linearFiltering;
      break;
    case '-':
        t += .05f;
        break;
    case '=':
        t -= .05f;
        break;
    case ' ':
        //cameraDir = make_float4(0, 0, 0, 1);
        animate = !animate;
        //cameraPos = make_float3(0.0, 5.0, -4.0);
      break;

    case 'v':
        cameraDir = make_float4(0, 0, 0, 1);
        cameraPos = make_float3(0.0, 5.0, -4.0);

    case 't':
        gpumode = !gpumode;
        break;

    default:
      break;
  }

  glutPostRedisplay();
}

void reshape(int x, int y) {
  glViewport(0, 0, x, y);

  glMatrixMode(GL_MODELVIEW);
  glLoadIdentity();

  glMatrixMode(GL_PROJECTION);
  glLoadIdentity();
  glOrtho(0.0, 1.0, 0.0, 1.0, 0.0, 1.0);
}

void cleanup() {
  sdkDeleteTimer(&timer);

  // add extra check to unmap the resource before unregistering it
  if (g_GraphicsMapFlag) {
    checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0));
    g_GraphicsMapFlag--;
  }

  // unregister this buffer object from CUDA C
  checkCudaErrors(cudaGraphicsUnregisterResource(cuda_pbo_resource));
  glDeleteBuffers(1, &pbo);
  cleanupCuda();
}

void initGLBuffers() {
  // create pixel buffer object
  glGenBuffers(1, &pbo);
  glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, pbo);
  glBufferData(GL_PIXEL_UNPACK_BUFFER_ARB, width * height * sizeof(GLubyte) * 4,
               0, GL_STREAM_DRAW_ARB);
  glBindBuffer(GL_PIXEL_UNPACK_BUFFER_ARB, 0);

  // register this buffer object with CUDA
  checkCudaErrors(cudaGraphicsGLRegisterBuffer(
      &cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard));
}


void initGL(int *argc, char **argv) {
  // initialize GLUT callback functions
  glutInit(argc, argv);
  glutInitDisplayMode(GLUT_RGB | GLUT_DOUBLE);
  glutInitWindowSize(width, height);
  glutCreateWindow("CUDA 3D texture");
  glutDisplayFunc(display);
  glutKeyboardFunc(keyboard);
  glutReshapeFunc(reshape);
  glutIdleFunc(idle);

  if (!isGLVersionSupported(2, 0) ||
      !areGLExtensionsSupported("GL_ARB_pixel_buffer_object")) {
    fprintf(stderr, "Required OpenGL extensions are missing.");
    exit(EXIT_FAILURE);
  }
}



////////////////////////////////////////////////////////////////////////////////
// Program main
////////////////////////////////////////////////////////////////////////////////
int main(int argc, char **argv) {
  pArgc = &argc;
  pArgv = argv;

  planets = (float4*)malloc(sizeof(float4) * numofplanets);
  planets[0] = make_float4(0, 5, 0, .7); //the 'sun' should be in the middle, radius of 1
  for (int i = 1; i < numofplanets; i++) {
      //planets[i] = make_float4(i*sin(i), 5, i*cos(i), (i * 1.0 / 10.0) + 0.1);
      planets[i] = make_float4(i, 5, 0, (i * 1.0 / 10.0));
  }
  //planets[3] = make_float4(7, 5, 0, 2);
  cudaError_t err = cudaMalloc((void**)&d_planets, sizeof(float4) * numofplanets);
  if (err != cudaSuccess) {
      fprintf(stderr, "Failed to allocate d_planets");
      exit(EXIT_FAILURE);
  }

  err = cudaMalloc((void**)&dh_output, sizeof(float) * 512);
  if (err != cudaSuccess) {
      fprintf(stderr, "Failed to allocate dh_output");
      exit(EXIT_FAILURE);
  }

  char *ref_file = NULL;

#if defined(__linux__)
  setenv("DISPLAY", ":0", 0);
#endif

  printf("%s Starting...\n\n", sSDKsample);

  if (checkCmdLineFlag(argc, (const char **)argv, "file")) {
    fpsLimit = frameCheckNumber;
    getCmdLineArgumentString(argc, (const char **)argv, "file", &ref_file);
  }

  // use command-line specified CUDA device, otherwise use device with highest
  // Gflops/s
  findCudaDevice(argc, (const char **)argv);

  if (ref_file) {
    //runAutoTest(ref_file, argv[0]);
  } else {
    initGL(&argc, argv);

    // OpenGL buffers
    initGLBuffers();

  }

  printf(
      "Press space to toggle animation\n"
      "Press W/S, A/D, and Q/E to move forward/back, left/right, and up/down\n"
      "Press I/K, J/L, and U/O to rotate the camera\n"
      "Press V to reset perspective and position.\n"
      "Press T to toggle between GPU and CPU mode. \n");
      

#if defined(__APPLE__) || defined(MACOSX)
  atexit(cleanup);
#else
  glutCloseFunc(cleanup);
#endif

  glutMainLoop();

  exit(EXIT_SUCCESS);
}
