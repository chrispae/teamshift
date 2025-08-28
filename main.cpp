#include <vector>
#include <iostream>

#include "mpi.h"

template <typename T>
T f(T x)
{
    return 2 * x;
}

using Rank = int;

template <typename T>
class Nearfield
{
public:
    Nearfield(const int boxsize, const int cutoff, const MPI_Comm &comm) : m_cutoff{cutoff}, m_comm{comm}, m_boxes(2 * m_cutoff + 1)
    {
        MPI_Comm_rank(m_comm, &m_rank);
        MPI_Comm_rank(comm, &m_numprocs);

        for (auto &box : m_boxes)
        {
            box.resize(boxsize);
        }
    }

    virtual void exchange() = 0;

protected:
    const int m_cutoff;
    const MPI_Comm &m_comm;
    Rank m_rank;    // no const allowed since cannot be initialized in pre-constructor
    int m_numprocs; // no const allowed since cannot be initialized in pre-constructor
    std::vector<std::vector<T>> m_boxes;
};

// teamshift-implementations
// naive: subcomms + ring exchanges
// handbuilt: global comm + rebuilt collectives
// optimzed: implement optimized driscol model in MPI

enum class TeamshiftImpl
{
    naive,
    global,
    advanced
};

template <typename T, TeamshiftImpl Impl>
class Teamshift : public Nearfield<T>
{
public:
    Teamshift(const int boxsize, const int cutoff, const MPI_Comm &comm) = delete;
};

template <typename T>
class Teamshift<T, TeamshiftImpl::naive> : public Nearfield<T>
{
public:
    Teamshift(const int boxsize, const int cutoff, const MPI_Comm &comm) : Nearfield<T>(boxsize, cutoff, comm) {}

    void exchange() override
    {
        std::cout << "Teamshift naive" << std::endl;
    }
};

template <typename T>
class Teamshift<T, TeamshiftImpl::advanced> : public Nearfield<T>
{
public:
    Teamshift(const int boxsize, const int cutoff, const MPI_Comm &comm) : Nearfield<T>(boxsize, cutoff, comm) {}
    
    void exchange() override
    {
        std::cout << "Teamshift advanced" << std::endl;
    }
};

int main(int argc, char *argv[])
{
    MPI_Init(nullptr, nullptr);

    Teamshift<int, TeamshiftImpl::naive> t1{1, 3, MPI_COMM_WORLD};
    t1.exchange();
    Teamshift<int, TeamshiftImpl::advanced> t2{1, 3, MPI_COMM_WORLD};
    t2.exchange();

    MPI_Finalize();
    return 0;
}
