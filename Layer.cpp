#include "Layer.h"

Layer::Layer(const std::size_t in_count, const std::size_t out_count, Activation act)
                        : in_count(in_count), out_count(out_count), activation(act) 
{

}