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
    #define CUDA_NOINLINE __noinline__
#else
    // If compiled with g++, clang, or MSVC, erase them
    #define CUDA_HOST_DEVICE
    #define CUDA_NOINLINE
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

inline std::vector<std::string> split(std::string s, const std::string delimiter) {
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

inline double combinedCoolingFunction(double rho, double T) {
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

inline double coolingFunction(double rho, double T, double Z) {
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

inline double fusionRateH(double rho, double T, double X) {
    const double epsilon0 = 1.07e-19; // J m^3 kg^-2 s^-1
    double T6 = T / 1e6; // Temperature in millions of Kelvin
    if (T6 < 4 || rho < 10) return 0; // No fusion below 1 million K
    return epsilon0 * rho * rho * X * X * pow(T6, 4);
}

inline double fusionRateHe(double rho, double T, double Y) {
    const double epsilon0 = 5.1e8; // J m^3 kg^-2 s^-1
    double T8 = T / 1e8; // Temperature in hundreds of millions of Kelvin
    if (T8 < 1 || rho < 10) return 0; // No fusion below 1 million K
    return epsilon0 * rho * rho * Y * Y * Y * pow(T8, -3) * exp(-44.42/T8);
}

inline CUDA_HOST_DEVICE double opacity(double rho, double T, float X) {
    return 0.034;
		//* (1.0 + X) + 4.34e21 * rho * pow(T, -3.5);
}

inline CUDA_HOST_DEVICE float opticalDepth(double kap, double rho, double width) {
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

inline void drawArrow(SDL_Renderer *renderer, Arrow arrow) {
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

class FluidCell;
struct Neighbors {
    FluidCell *top, *bottom, *left, *right = nullptr;
};

class VelocityVector {
	public:
        CUDA_HOST_DEVICE VelocityVector(double vx_ = 0, double vy_ = 0, double ax_ = 0, double ay_ = 0): vx(vx_), vy(vy_), ax(ax_), ay(ay_) {}
        CUDA_HOST_DEVICE VelocityVector operator+(VelocityVector& other) {
            VelocityVector added(this->vx + other.vx, this->vy + other.vy, other.ax, other.ay);
            return added;
        }
        CUDA_HOST_DEVICE VelocityVector operator/(double d) {
            VelocityVector divided(this->vx/d, this->vy/d, ax, ay);
            return divided;
        }
        CUDA_HOST_DEVICE VelocityVector operator-(VelocityVector& other) {
            VelocityVector subtracted(this->vx - other.vx, this->vy - other.vy, other.ax, other.ay);
            return subtracted;
        }
        CUDA_HOST_DEVICE VelocityVector operator*(double d) {
            VelocityVector divided(this->vx*d, this->vy*d, ax, ay);
            return divided;
        }

        CUDA_HOST_DEVICE double getVx() {
            return vx;
        }
        CUDA_HOST_DEVICE double getVy() {
            return vy;
        }
        CUDA_HOST_DEVICE double getAx() {
            return ax;
        }
        CUDA_HOST_DEVICE double getAy() {
            return ay;
        }

		void setVx(double v);
		void setVy(double v);
		void accelerate();
		//CUDA_HOST_DEVICE double getMag();
        CUDA_HOST_DEVICE double getMag() {
            return std::sqrt(getVx()*getVx()+getVy()*getVy());
            // return pow(vx*vx+vy*vy,1/2);
        }

	private:
		double vx, vy, ax, ay;


};


class FluidCell {
	public:
		//FluidCell::FluidCell(FluidCell *parent, uint32_t depth, uint32_t idx, double mass, double width, double height, double temp, float X=0.8, float Y=0.15, float Z=0.05);

		FluidCell(FluidCell *parent, uint32_t depth, uint32_t idx, double mass, double width, double height, double temp, float X=0.8, float Y=0.15, float Z=0.05): parent(parent), depth(depth), index(idx), mass(mass), width(width), height(height), temperature(temp), nw(nullptr), ne(nullptr), sw(nullptr), se(nullptr) {

			// size is the physical area
			size = width * height;
			density = mass/size;
			setX(X);
			setY(Y);
			setZ(Z);
			double nonMet = (hydrogen+helium);
			double cv = consts::r/(consts::HMol*hydrogen/nonMet+consts::HeMol*helium/nonMet)/(1.4-1);
			e = cv*temperature*density;
			// std::cout << e << std::endl;
			double kap = opacity(getDensity(),getTemp(false),getX());
			double tau = opticalDepth(kap, getDensity(), sqrt(getSize()));
			double rad_pressure = 1/3*consts::sig_sb*pow(temperature,4)/consts::c*(1 - exp(-tau));
			pressure = (1.4-1)*e + rad_pressure;
			velocity = VelocityVector();
			neighbors = Neighbors();
			gravPotential = 0;
		}


		//CUDA_HOST_DEVICE double getCv();
        CUDA_HOST_DEVICE double getCv() {
            double nonMet = (hydrogen+helium);
            return consts::r/(consts::HMol*hydrogen/nonMet+consts::HeMol*helium/nonMet)/(1.4-1);
        }

		//CUDA_HOST_DEVICE double getMass();
        CUDA_HOST_DEVICE double getMass() {
            //absorbChildProps();
            return mass;
        }

		//CUDA_HOST_DEVICE double getSize();
        CUDA_HOST_DEVICE double getSize() {
            return size;
        }

		//CUDA_HOST_DEVICE double getWidth();
        CUDA_HOST_DEVICE double getWidth() {
            return width;
        }

		//CUDA_HOST_DEVICE double getHeight();
        CUDA_HOST_DEVICE double getHeight() {
            return height;
        }

		//CUDA_HOST_DEVICE double getDensity();
        CUDA_HOST_DEVICE double getDensity() {
            //absorbChildProps();
            return mass/size;
        }

        CUDA_HOST_DEVICE double getTemp(bool recalculate=true) {
            if (recalculate) {
                // double cv = consts::r/consts::HMol/(1.4-1);
                if (mass == 0) {
                    // std::cout << mass << std::endl;
                    temperature = 0;
                } else {
                    temperature = gete(false)/(getDensity()*getCv());
                }
            }
            return temperature;
        }

		//CUDA_HOST_DEVICE void setTemp(double t);
        CUDA_HOST_DEVICE void setTemp(double t) {
            temperature = t;
        }

		//CUDA_HOST_DEVICE double getPressure(bool recalculate=true);
        CUDA_HOST_DEVICE CUDA_NOINLINE double getPressure(bool recalculate=true) {
            // double oldPressure = pressure;
            if (recalculate) {
                // pressure = getDensity()/consts::HMol * consts::r * getTemp();
                double kap = opacity(getDensity(),getTemp(false),getX());
                double tau = opticalDepth(kap, getDensity(),
sqrt(getSize()));
                double rad_pressure = 1/3*consts::sig_sb*pow(temperature,4)/consts::c*(1 - exp(-tau));
                pressure = (1.4 - 1)*gete(false) + rad_pressure;
            }

            double degen_pressure = 1/8*std::pow(3/consts::PI,1/3)*consts::h*consts::c*std::pow(getDensity()/consts::mH, 4/3);
            //pressure = std::max(degen_pressure, pressure);
            pressure = fmax(degen_pressure, pressure);
            if (pressure == degen_pressure) degenerate = 1;
            else degenerate = 0;

            return pressure;
        }

		//CUDA_HOST_DEVICE void setPressure(double p);
        CUDA_HOST_DEVICE void setPressure(double p) {
            pressure = p;
        }

		//CUDA_HOST_DEVICE void setMass(double m);
        CUDA_HOST_DEVICE void setMass(double m) {
            if (m > 1e-8*getSize() && std::isfinite(m)) {
                mass = m;
            } else {
                mass = 1e-8*getSize();
                // e = 0;
                // E = 0;
                // pressure = 0;
                // temperature = 0;
            }
        }

		void addMass(double m);
		//CUDA_HOST_DEVICE float getX();
		CUDA_HOST_DEVICE float getX() {
            // hydrogen = hydrogen/(hydrogen+helium+metals);
            return hydrogen;
        }

		//CUDA_HOST_DEVICE void setX(float h);
        CUDA_HOST_DEVICE void setX(float h) {
            if (h < 0) hydrogen = 0;
            else if (h > 1) hydrogen = 1;
            else hydrogen = h;
            // if (round(mass) > 0) {

            // } else {
            //     // std::cout << mass << " " << h << std::endl;
            //     hydrogen = 0;
            //     // hydrogen = h;
            // }

        }

		//CUDA_HOST_DEVICE float getY();
        CUDA_HOST_DEVICE float getY() {
            // helium = helium/(hydrogen+helium+metals);
            return helium;
        }

		//CUDA_HOST_DEVICE void setY(float h);
        CUDA_HOST_DEVICE void setY(float he) {
            if (he < 0) helium = 0;
            else if (he > 1) helium = 1;
            else helium = he;
            // if (round(mass) > 0) {

            // } else {
            //     helium = 0;
            //     // helium = he;
            // }
        }

		//CUDA_HOST_DEVICE float getZ();
		CUDA_HOST_DEVICE float getZ() {
            // metals = 1 - hydrogen - helium;
            // metals = metals/(hydrogen+helium+metals);
            return metals;
        }

		//CUDA_HOST_DEVICE void setZ(float h);
        CUDA_HOST_DEVICE void setZ(float Z) {
            if (Z < 0) metals = 0;
            else if (Z > 1) metals = 1;
            else metals = Z;

        }

		void HtoHe(float dX);
		void HetoZ(float dY);
		//CUDA_HOST_DEVICE double gete(bool recalculate=true);
        CUDA_HOST_DEVICE double gete(bool recalculate=true) {
            if (recalculate) {
                // if (round(getDensity()*1000) == 0) e = 0;
                // else
                e = getCv()*getTemp(false)*getDensity();
                // e = E - 1/2*getDensity()*velocity.getMag()*velocity.getMag();
            }
            return e;
        }

		//CUDA_HOST_DEVICE void sete(double energy);
        CUDA_HOST_DEVICE void sete(double energy) {
            if (mass > 0 && energy > 0) {
                e = energy;
            } else {
                e = 0;
                // mass = 0;
                // E = 0;
            }
        }

		//CUDA_HOST_DEVICE double getE(bool recalculate=true);
		CUDA_HOST_DEVICE double getE(bool recalculate=false)
{
            // if (recalculate) {
            //     E = e + 1/2*getDensity()*velocity.getMag()*velocity.getMag();
            // }
            return E;
        }

		//CUDA_HOST_DEVICE void setE(double energy);
        CUDA_HOST_DEVICE void setE(double energy) {
            if (mass > 0 && energy > 0) {
                E = energy;
            } else {
                E = 0;
                // mass = 0;
                // e = 0;
            }
        }

		void pressGrad(double pg);
		uint getDegenerate();
		//CUDA_HOST_DEVICE double getFusionEnergy();
        CUDA_HOST_DEVICE double getFusionEnergy() {
            return fusionE;
        }

		//CUDA_HOST_DEVICE void setFusionEnergy(double fE);
        CUDA_HOST_DEVICE void setFusionEnergy(double fE) {
            fusionE = fE;
        }

		//CUDA_HOST_DEVICE double getGravPotential();
        CUDA_HOST_DEVICE double getGravPotential() {
            return gravPotential;
        }

		//CUDA_HOST_DEVICE void setGravPotential(double u);
        CUDA_HOST_DEVICE void setGravPotential(double u) {
            gravPotential = u;
        }

		//CUDA_HOST_DEVICE FluidCell *getRight();
		//CUDA_HOST_DEVICE FluidCell *getLeft();
		//CUDA_HOST_DEVICE FluidCell *getTop();
		//CUDA_HOST_DEVICE FluidCell *getBottom();
        CUDA_HOST_DEVICE FluidCell *getRight() {
            return neighbors.right;
        }
        CUDA_HOST_DEVICE FluidCell *getLeft() {
            return neighbors.left;
        }
        CUDA_HOST_DEVICE FluidCell *getTop() {
            return neighbors.top;
        }
        CUDA_HOST_DEVICE FluidCell *getBottom() {
            return neighbors.bottom;
        }
		
		void setRight(FluidCell *neighbor);
		void setLeft(FluidCell *neighbor);
		void setTop(FluidCell *neighbor);
		void setBottom(FluidCell *neighbor);
		void transferMass(FluidCell *other, double m);
		void setVelocity(double vx, double vy);
		//CUDA_HOST_DEVICE void setVelocity(VelocityVector v);
        CUDA_HOST_DEVICE void setVelocity(VelocityVector v) {
            if (v.getMag() == 0.0) {
                //std::cout << "zero vel dens: " << getDensity() << std::endl;
            }
            velocity = v;
        }

		//CUDA_HOST_DEVICE VelocityVector getVelocity();
		CUDA_HOST_DEVICE VelocityVector getVelocity() {
            // return VelocityVector(0,1);
            return velocity;
        }

		void refine();
		//CUDA_HOST_DEVICE bool hasChildren();
        CUDA_HOST_DEVICE bool hasChildren() {
            return ((nw != nullptr) || (ne != nullptr) || (sw != nullptr) || (se != nullptr));
        }

		//CUDA_HOST_DEVICE void absorbChildProps();
        CUDA_HOST_DEVICE __inline__ void absorbChildProps() {
            if (isLeaf()) return;
            FluidCell *children[4] {nw, ne, sw, se};
            double totMass = 0;
            double tote = 0;
            double totE = 0;
            double totFusE = 0;
            double avgX = 0;
            double avgY = 0;
            double avgZ = 0;
            double avgTemp = 0;
            double avgPressure = 0;
            double avgGravPotential = 0;

            for (int i = 0; i < 4; i++) {
                totMass += children[i]->getMass();
                tote += children[i]->gete(false);
                totE += children[i]->getE(false);
                totFusE += children[i]->getFusionEnergy()*children[i]->getMass();
                avgTemp += children[i]->getTemp(false);
                avgPressure += children[i]->getPressure(false);
                avgGravPotential += children[i]->getGravPotential();
                avgX += children[i]->getX()*children[i]->getMass();
                avgY += children[i]->getY()*children[i]->getMass();
                avgZ += children[i]->getZ()*children[i]->getMass();
            }

            avgTemp /= 4;
            avgPressure /= 4;
            avgGravPotential /= 4;
            tote /= 4;
            totE /= 4;
            totFusE /= 4;
            avgX /= totMass;
            avgY /= totMass;
            avgZ /= totMass;

            setMass(totMass);
            sete(tote);
            setE(totE);
            setFusionEnergy(totFusE);
            setTemp(avgTemp);
            setPressure(avgPressure);
            setGravPotential(avgGravPotential);
            setX(avgX);
            setY(avgY);
            setZ(avgZ);
        }

		void coarsen();
		//CUDA_HOST_DEVICE bool isLeaf();
        CUDA_HOST_DEVICE bool isLeaf() {
            return !(hasChildren());
        }

		FluidCell *nw = nullptr; FluidCell *ne = nullptr;
		FluidCell *sw = nullptr; FluidCell *se = nullptr;
        FluidCell *parent;
        uint32_t depth, index;
        VelocityVector newVelocity;
        VelocityVector newVelocityx, newVelocityy;
        double newMass, newE;
        double newMassx, newMassy, newEx, newEy;
        float newX, newY, newZ;
        float newXx, newXy, newYx, newYy, newZx, newZy;
        float massODs, EODs; // overdraw scale
        bool shouldRefine = false;
        bool shouldCoarsen = false;
        bool refinedThisStep = false;
        double PG = 0;
    private:
        double mass, e, E;
        double size, density, temperature, pressure, gravPotential, width, height, fusionE;
        uint degenerate;
        int row, col;
        VelocityVector velocity;
        Neighbors neighbors;
        float hydrogen, helium, metals;
	
};

class Source;
class FluidGrid;
class Star;
class Simulator;
//: public std::allocator<T>
template <typename T> class CudaAllocator {
	public:
		using value_type = T;
		
		T* allocate(std::size_t n) {
			T* p = nullptr;
			if (n > 0) {
				cudaMallocManaged(&p, sizeof(T)*n);
			}
			return p;
		}

		void deallocate(T *p, std::size_t n) {
			cudaFree(p);
		}
		
};

extern "C" void launch_advect_kernel(int blocks, int threads, std::vector<FluidCell*,CudaAllocator<FluidCell*>> leaves, int step, bool& minSizeSmall, double minSize, float& maxFracTraveled, double& thisMaxDensity, double& maxDensity, double& totMass, double& maxV, float dt);  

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


