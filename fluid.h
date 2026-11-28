#include <cmath>
#include <iostream>
#include <SDL2/SDL.h>
//#include <SDL2/SDL_ttf.h>
// #include <SDL.h>
#include <cstdlib>
#include <vector>
#include <map>

#if defined(__CUDACC__)
    // If compiled with NVCC, keep the CUDA specifiers
    #define CUDA_HOST_DEVICE __host__ __device__
#else
    // If compiled with g++, clang, or MSVC, erase them
    #define CUDA_HOST_DEVICE
#endif

namespace consts {
    const double HMol = 1.008e-3;
    const double HeMol = 4.003e-3;
    const double kb = 1.380649e-23;
    const double Na = 6.02214076e23;
    const double h = 6.626e-34;
    const double r = kb*Na;
    const double QH_He = 4.3e-12;
    const double QHe_C = 1.17e-12;
    const double c = 2.998e8;
    const double mH = 1.67e-27;
    const double sig_sb = 5.6704e-8;
    const double a = 4*sig_sb/c;
	
    const double HCv = 10730;

    const double g = -9.8;
    const double EARTH_ORBIT = 1.5e11;
    const double EARTH_MASS = 6e24;
    const double SUN_MASS = 2e30;
    // const double G = 6.67e-11;
    const double G = 6.67e-11; // in 2D
    const double PI = M_PI;
    // const double GRID_WIDTH = 1.4E9;
    // const double GRID_HEIGHT = 1.4E9;
    const int GRID_WIDTH = 800;
    const int GRID_HEIGHT = 800;
    const float dt = 0.01;
    const int N_ROWS = 100;
    const int N_COLS = 100;
    const double delta_x = GRID_WIDTH / N_COLS;
    const double delta_y = GRID_HEIGHT / N_ROWS;

    // const double N_TAIL = 100;
    const double YEAR = 365.24 * 24 * 60 * 60;
    const double SCALE_TIME = 1;

    
}
enum Direction {LEFT, RIGHT, UP, DOWN};
enum Property {MASS, MOMENTUM, ENERGY, HYDROGEN, HELIUM, METALS};
// cell properties
// const uint MASS = 0;
// const uint TEMPERATURE = 1;
// const uint PRESSURE = 2;
// const uint SMOKEMASS = 3;
// const uint E = 4;
// const uint R = 5;
// const uint G = 6;
// const uint B = 7;
// const uint GRAVITY = 8;
// const uint HYDROGEN = 9;
// const uint HELIUM = 10;
// // mouse modes
// const uint SMOKE = 0;
// const uint VELOCITY = 1;
// const uint SOURCE = 2;
// // source types
// const uint SMOKEGUN = 0;
// const uint POINTSOURCE = 1;
// const uint FAN = 2;

// const uint MAXSOURCES = 10;

struct position {
    public:
        double x, y;
};

std::vector<std::string> split(std::string s, const std::string delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    size_t last = 0; 
    size_t next = 0; 
    while ((next = s.find(delimiter, last)) != std::string::npos) {   
        token = s.substr(last, next-last);
        tokens.push_back(token);   
        last = next + delimiter.length(); 
    } 
    tokens.push_back(s.substr(last));

    return tokens;
}

// double coolingFunction(double T) {
//     if (T < 1e4) {
//         return 0; // Negligible atomic cooling below 10,000 K
//     } else if (T < 1e5) {
//         return 1e-22 * T; // Line cooling scales linearly
//     } else if (T < 1e6) {
//         return 1e-23 * T * T; // Bremsstrahlung and line cooling
//     } else {
//         return 1e-24 * sqrt(T); // Bremsstrahlung dominant
//     }
// }

double combinedCoolingFunction(double rho, double T) {
    // Constants
    const double C_mol = 1e-27; // Molecular cooling coefficient
    const double C_dust = 1e-25; // Dust cooling coefficient
    const double C_line = 1e-22; // Atomic line cooling coefficient

    double Lambda_mol = 0.0f;
    double Lambda_line = 0.0f;
    double Lambda_dust = 0.0f;
    double Lambda_brem = 0.0f;

    // Molecular cooling (10 K < T < 2000 K)
    if (T >= 10 && T < 2000) {
        Lambda_mol = C_mol * std::pow(T, 4.5);
    }

    // Atomic line cooling (10,000 K < T < 1,000,000 K)
    if (T >= 1e4 && T < 1e6) {
        Lambda_line = (T < 1e5) ? C_line * T : C_line * std::pow(T, 2);
    }

    // Dust cooling (T < 1000 K)
    if (T < 1000) {
        Lambda_dust = C_dust * std::sqrt(T);
    }

    // Bremsstrahlung cooling
    if (T > 1e6) {
        Lambda_brem = 1e-24 * std::sqrt(T);
    }

    // Total cooling
    return rho * rho * (Lambda_mol + Lambda_line + Lambda_dust);
}

double coolingFunction(double rho, double T, double Z) {
    // Constants
    const double C_H = 7.5e-19;     // Hydrogen cooling coefficient
    const double C_He = 9.1e-27;    // Helium cooling coefficient
    const double C_ff = 1.42e-27;   // Free-free cooling coefficient
    const double C_mol = 1e-27;     // Molecular cooling coefficient
    const double C_dust = 1e-25;    // Dust cooling coefficient
    const double Z_solar = 0.02;    // Solar metallicity

    // Hydrogen and Helium cooling
    double Lambda_H_He = 0.0f;
    if (T > 10000) {
        Lambda_H_He = C_H * exp(-118400 / T) + C_He * exp(-473600 / T);
    }

    // Metal cooling
    double Lambda_metal = 0.0f;
    if (T > 1e4 && T <= 1e5) {
        Lambda_metal = Z / Z_solar * 1e-23 * T;
    } else if (T > 1e5 && T <= 1e6) {
        Lambda_metal = Z / Z_solar * 1e-22;
    } else if (T > 1e6) {
        Lambda_metal = Z / Z_solar * 1e-23 / T;
    }

    // Free-free cooling
    double Lambda_ff = 0.0f;
    if (T > 1e7) {
        Lambda_ff = C_ff * sqrt(T);
    }

    // Molecular cooling
    double Lambda_mol = 0.0f;
    if (T < 2000) {
        Lambda_mol = C_mol * pow(T, 4.5);
    }

    // Dust cooling
    double Lambda_dust = 0.0f;
    if (T < 1000) {
        Lambda_dust = C_dust * sqrt(T);
    }

    // Total net cooling rate
    double Lambda_net = Lambda_H_He + Lambda_metal + Lambda_ff + Lambda_mol + Lambda_dust;

    // Return cooling rate per unit volume
    return rho * rho * Lambda_net; // Cooling rate in erg/cm^3/s
}

double fusionRateH(double rho, double T, double X) {
    const double epsilon0 = 1.07e-19; // J m^3 kg^-2 s^-1
    double T6 = T / 1e6; // Temperature in millions of Kelvin
    if (T6 < 4 || rho < 10) return 0; // No fusion below 1 million K
    return epsilon0 * rho * rho * X * X * pow(T6, 4);
}

double fusionRateHe(double rho, double T, double Y) {
    const double epsilon0 = 5.1e8; // J m^3 kg^-2 s^-1
    double T8 = T / 1e8; // Temperature in hundreds of millions of Kelvin
    if (T8 < 1 || rho < 10) return 0; // No fusion below 1 million K
    return epsilon0 * rho * rho * Y * Y * Y * pow(T8, -3) * exp(-44.42/T8);
}

CUDA_HOST_DEVICE double opacity(double rho, double T, float X) {
    return 0.034;
		//* (1.0 + X) + 4.34e21 * rho * pow(T, -3.5);
}

CUDA_HOST_DEVICE float opticalDepth(double kap, double rho, double width) {
    return kap*rho*width;
}

struct Arrow {
    int startX;
    int startY;
    int dx;
    int dy;
    int endX = startX+dx;
    int endY = startY+dy;
};

void drawArrow(SDL_Renderer *renderer, Arrow arrow) {
    SDL_RenderDrawLine(renderer, arrow.startX, arrow.startY, arrow.endX, arrow.endY);
    float theta;
    if ((arrow.endX-arrow.startX) == 0) {
        theta = arrow.dy > 0 ? consts::PI/2 : -consts::PI/2;
    } else {
        // theta = std::atan(arrow.dy/arrow.dx);
        theta = std::atan2(arrow.dy,arrow.dx);
        // if (arrow.dx < 0) theta = theta - consts::PI;
    }
    float phi = 30*consts::PI/180;
    // float phi = 0.0f;
    SDL_RenderDrawLine(renderer, arrow.endX, arrow.endY, arrow.endX-5*std::cos(theta+phi), arrow.endY-5*std::sin(theta+phi));
    SDL_RenderDrawLine(renderer, arrow.endX, arrow.endY, arrow.endX-5*std::cos(theta-phi), arrow.endY-5*std::sin(theta-phi));
}

struct TreeLoc {
    uint32_t depth;
    uint32_t index;
};
struct xyPos {
    double x, y;
};

struct Neighbors;
class VelocityVector;
class FluidCell;
class Source;
class FluidGrid;
class Star;
class Simulator;

extern "C" void launch_advect_kernel(int blocks, int threads, std::vector<FluidCell*> leaves, int step, bool& minSizeSmall, double minSize, float maxFracTraveled, long double& thisMaxDensity, long double& maxDensity, long double& totMass, double& maxV, float dt);  

/*__global__ void advect_kernel(std::vector<FluidCell*> leaves, bool& minSizeSmall, double minSize, float maxFracTraveled, double& thisMaxDensity, double& maxDensity, double& maxV, float dt);
__global__ void advect_kernel2(std::vector<FluidCell*> leaves);
__global__ void advect_kernel3(std::vector<FluidCell*> leaves, bool& minSizeSmall, double minSize, double& thisMaxDensity, double& maxDensity, float dt);
__global__ void advect_kernel4(std::vector<FluidCell*> leaves, double& totMass);

void launch_advect_kernel(int blocks, int threads, std::vector<FluidCell*> leaves, int step, bool& minSizeSmall, double minSize, float maxFracTraveled, double& thisMaxDensity, double& maxDensity, double& totMass, double& maxV, float dt) {
	if (step == 1) {
		advect_kernel<<<blocks, threads>>>(leaves, minSizeSmall, minSize, maxFracTraveled, thisMaxDensity, maxDensity, maxV, dt);
	} else if (step == 2) {
		advect_kernel2<<<blocks, threads>>>(leaves);
	} else if (step == 3) {
		advect_kernel3<<<blocks, threads>>>(leaves, minSizeSmall, minSize, thisMaxDensity, maxDensity, dt);
	} else if (step == 4) {
		advect_kernel4<<<blocks, threads>>>(leaves, totMass);
	}
	cudaDeviceSynchronize();
}*/


