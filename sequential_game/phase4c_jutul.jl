# JutulDarcy 0.2.38 benchmark with independent facility control and well solves.
using JutulDarcy
using JutulDarcy.Jutul: CartesianMesh, replace_variables!
using DelimitedFiles

function simulate_case(path)
    n = 8
    day = 86400.0
    rock = readdlm(joinpath(path,"rock.csv"),',')
    well_data = readdlm(joinpath(path,"wells_input.csv"),',')
    requests = readdlm(joinpath(path,"requests.csv"),',')
    md = 9.869233e-16
    mesh = CartesianMesh((n,n,n),(480.,240.,48.).*0.3048)
    domain = reservoir_domain(mesh; permeability = md.*permutedims(rock[:,1:3]),
                              porosity = rock[:,4])
    tags = (:A,:B)
    wells = [setup_well(domain,[Tuple(Int.(row[1:3]))]; WI=[row[4]],
                        name=tag,simple_well=false,radius=1e-4)
             for (row,tag) in zip(eachrow(well_data),tags)]
    densities = [1030.,650.]
    system = ImmiscibleSystem((LiquidPhase(),VaporPhase());reference_densities=densities)
    model,parameters = setup_reservoir_model(domain,system;wells=wells,backend=:csc)
    replace_variables!(model;RelativePermeabilities=BrooksCoreyRelativePermeabilities(system,[2.,2.],[.15,0.]))
    density = JutulDarcy.ConstantCompressibilityDensities(p_ref=10e6,density_ref=densities,
                                                          compressibility=[0.,0.])
    replace_variables!(model;PhaseMassDensities=density)
    reservoir = reservoir_model(model)
    parameters[:Reservoir][:PhaseViscosities][1,:] .= .001
    parameters[:Reservoir][:PhaseViscosities][2,:] .= .00006
    reservoir.secondary_variables[:FluidVolume] =
        JutulDarcy.LinearlyCompressiblePoreVolume(reference_pressure=10e6,expansion=1e-9)
    reservoir.parameters[:StaticFluidVolume] = pop!(reservoir.parameters,:FluidVolume)
    parameters[:Reservoir][:StaticFluidVolume] = pop!(parameters[:Reservoir],:FluidVolume)
    initial = setup_reservoir_state(model;Pressure=rock[:,5],Saturations=[1.,0.])
    function make_forces(rates)
        controls = Dict(tag => InjectorControl(TotalRateTarget(rate),[0.,1.];density=650.,phases=((2,1.),))
                        for (tag,rate) in zip(tags,rates))
        limits = Dict(tag => (bhp=well_data[i,5],rate=rates[i]) for (i,tag) in enumerate(tags))
        setup_reservoir_forces(model;control=controls,limits=limits,set_default_limits=false)
    end
    # Use three-hour reporting steps to align timestep and integrate rate through switching.
    steps = 8
    forces = [make_forces(row) for row in eachrow(requests) for _ in 1:steps]
    result = simulate_reservoir(initial,model,fill(day/steps,length(forces));
                               parameters=parameters,forces=forces,info_level=-1)
    @assert length(result.states)==length(forces)
    rates = hcat((result.wells[tag,:rate] for tag in tags)...)
    bhp = hcat((result.wells[tag,:bhp] for tag in tags)...)
    integrated_mass = cumsum(rates.*(day/steps*650.);dims=1)
    ends = steps:steps:length(forces)
    writedlm(joinpath(path,"jutul_wells.csv"),
             hcat(collect(1:length(ends)),bhp[ends,:],rates[ends,:],integrated_mass[ends,:]),',')
    open(joinpath(path,"jutul_fields.csv"),"w") do f
        for i in ends
            s = result.states[i]
            writedlm(f,hcat(s[:Pressure],s[:Saturations][2,:]),',')
        end
    end
    println("Completed ",path)
end

for geology in ("homogeneous","upper_ness")
    simulate_case(joinpath(only(ARGS),geology))
end
