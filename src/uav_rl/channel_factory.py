from uav_rl.channel import AlHouraniChannel, SionnaChannel
from uav_rl.configuration import ProjectConfig
from uav_rl.scene import UAVScene


def create_channel(
    settings: ProjectConfig,
    uav_scene: UAVScene,
) -> SionnaChannel | AlHouraniChannel:
    options = settings.raw.get("channel", {})

    if not isinstance(options, dict):
        raise ValueError("channel must be a mapping.")

    model = options.get("model", "sionna")
    communication = settings.communication

    if model == "sionna":
        ray_tracing = settings.ray_tracing

        # Preserve the existing training runner's Sionna arguments.
        return SionnaChannel(
            scene=uav_scene.scene,
            receivers=uav_scene.users,
            transmit_power_dbm=communication["transmit_power_dbm"],
            bandwidth_hz=communication["bandwidth_hz"],
            temperature_k=communication["temperature_k"],
            noise_figure_db=communication["noise_figure_db"],
            num_subcarriers=communication["num_subcarriers"],
            max_depth=ray_tracing["max_depth"],
            los=ray_tracing["los"],
            specular_reflection=ray_tracing["specular_reflection"],
            diffuse_reflection=ray_tracing["diffuse_reflection"],
            refraction=ray_tracing["refraction"],
            samples_per_src=ray_tracing["samples_per_src"],
            max_num_paths_per_src=ray_tracing["max_num_paths_per_src"],
        )

    if model == "al_hourani":
        parameters = options.get("al_hourani")

        if not isinstance(parameters, dict):
            raise ValueError("channel.al_hourani must be a mapping.")

        required = ("a", "b", "eta_los_db", "eta_nlos_db")
        missing = [key for key in required if key not in parameters]

        if missing:
            raise ValueError("Missing Al-Hourani parameters: " + ", ".join(missing))

        return AlHouraniChannel(
            uav_scene=uav_scene,
            transmit_power_dbm=communication["transmit_power_dbm"],
            bandwidth_hz=communication["bandwidth_hz"],
            temperature_k=communication["temperature_k"],
            noise_figure_db=communication["noise_figure_db"],
            a=parameters["a"],
            b=parameters["b"],
            eta_los_db=parameters["eta_los_db"],
            eta_nlos_db=parameters["eta_nlos_db"],
        )

    raise ValueError(
        f"Unknown channel model {model!r}. " "Expected 'sionna' or 'al_hourani'."
    )
